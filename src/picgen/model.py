"""Kaggle-compatible Model.predict interface."""

from __future__ import annotations

import gc
import inspect
import logging
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from picgen.generate.diffusion import find_local_model_dir
from picgen.generate.llm_svg import (
    fallback_svg_for_prompt,
    llm_svg_available,
    should_route_to_llm_svg,
)
from picgen.generate.prompts import classify_category
from picgen.postprocess.metric_opt import MetricOptConfig
from picgen.runtime.offline import enable_offline_mode, resolve_weights_dir
from picgen.runtime.timeout import Deadline
from picgen.svg.constraints import SVGConstraints
from picgen.svg.fallback import DEFAULT_SVG
from picgen.svg.sanitize import ensure_valid_svg

LOGGER = logging.getLogger("picgen.model")

DEFAULT_DIFFUSION_CANDIDATES = 2

_DIFFUSION_BACKEND_KEYS = {
    "seed",
    "candidates",
    "num_candidates",
    "questions",
    "ocr_guard",
    "metric_opt",
    "preprocess_aware_rerank",
    "aesthetic_weight",
    "alignment_weight",
    "ocr_penalty_weight",
    "vectorizers",
    "dual_vectorizer",
    "early_stop_score",
    "time_budget_seconds",
    "paligemma_rerank",
    "require_paligemma_rerank",
    "resolution",
    "steps",
    "guidance_scale",
    "text_risk_penalty",
    "text_risk_penalty_strength",
}


def diffusion_available(weights_dir: str | None = None) -> bool:
    try:
        import diffusers  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return find_local_model_dir(resolve_weights_dir(weights_dir)) is not None


def _malloc_trim() -> None:
    """Return unused glibc heap pages to the OS after a long predict loop."""
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6")
        trim = getattr(libc, "malloc_trim", None)
        if callable(trim):
            trim(0)
    except Exception:
        LOGGER.debug("malloc_trim skipped", exc_info=True)


def release_accelerator_memory() -> None:
    """Drop Python garbage and empty the CUDA cache when a GPU is present."""
    gc.collect()
    try:
        import torch
    except ImportError:
        _malloc_trim()
        return
    cuda = getattr(torch, "cuda", None)
    if cuda is not None:
        try:
            if cuda.is_available():
                empty_cache = getattr(cuda, "empty_cache", None)
                if callable(empty_cache):
                    empty_cache()
                ipc_collect = getattr(cuda, "ipc_collect", None)
                if callable(ipc_collect):
                    ipc_collect()
        except Exception:
            LOGGER.debug("CUDA cache cleanup failed", exc_info=True)
    _malloc_trim()


def _coerce_description(description: Any) -> str:
    """Normalize Kaggle / pandas prompt values to a plain string."""
    if description is None:
        return ""
    if isinstance(description, bytes):
        return description.decode("utf-8", errors="replace")
    if isinstance(description, str):
        return description
    return str(description)


def _unwrap_backend(backend: Any) -> Any:
    current = backend
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        inner = getattr(current, "_inner", None)
        if inner is None:
            return current
        current = inner
    return backend


def _call_generate(backend: Any, description: str, questions: list[dict[str, Any]] | None) -> str:
    generate = backend.generate
    try:
        parameters = inspect.signature(generate).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "questions" in parameters:
        return generate(description, questions=questions)
    return generate(description)


def _release_object(target: Any) -> None:
    if target is None:
        return
    releaser = getattr(target, "release", None) or getattr(target, "unload", None)
    if callable(releaser):
        try:
            releaser()
        except Exception:
            LOGGER.debug("failed to release %s", type(target).__name__, exc_info=True)


class _VtracerDiffusionAdapter:
    """Temporarily route pipeline raster conversion through the vtracer backend."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def generate(self, description: str, questions: list[dict[str, Any]] | None = None) -> str:
        import picgen.generate.pipeline as pipeline_mod
        from picgen.vectorize.vtracer_backend import image_to_svg_vtracer

        original = pipeline_mod.image_to_svg

        def _convert(image: Any, *args: Any, **kwargs: Any) -> str:
            return image_to_svg_vtracer(image)

        pipeline_mod.image_to_svg = _convert
        try:
            return _call_generate(self._inner, description, questions)
        finally:
            pipeline_mod.image_to_svg = original

    def cancel_generation(self) -> None:
        cancel = getattr(self._inner, "cancel_generation", None)
        if callable(cancel):
            cancel()

    def clear_prompt_state(self) -> None:
        clearer = getattr(self._inner, "clear_prompt_state", None)
        if callable(clearer):
            clearer()

    def best_completed_svg(self, run_id: Any | None = None) -> str | None:
        getter = getattr(self._inner, "best_completed_svg", None)
        if not callable(getter):
            return None
        try:
            return getter(run_id=run_id)
        except TypeError:
            return getter()

    def begin_predict_run(self, run_id: Any) -> None:
        starter = getattr(self._inner, "begin_predict_run", None)
        if callable(starter):
            starter(run_id)
        else:
            setattr(self._inner, "_pending_run_id", run_id)

    def release(self) -> None:
        _release_object(self._inner)

    def unload(self) -> None:
        self.release()


class _HybridLLMSVGAdapter:
    """Pool an offline LLM / geometric SVG with diffusion candidates."""

    def __init__(self, inner: Any, owner: "Model") -> None:
        self._inner = inner
        self._owner = owner
        self._llm = None

    def generate(self, description: str, questions: list[dict[str, Any]] | None = None) -> str:
        diffusion_svg = ensure_valid_svg(_call_generate(self._inner, description, questions))
        category = classify_category(description)
        self._owner.last_hybrid = {
            "routed": False,
            "selected": "diffusion",
            "diffusion_score": None,
            "llm_score": None,
            "category": category,
        }
        if not self._owner._local_llm_weights_available():
            self._owner.last_hybrid["reason"] = "missing_llm_weights"
            LOGGER.info("hybrid_llm_svg skipped: local LLM weights are not on disk")
            return diffusion_svg
        if not should_route_to_llm_svg(description, category):
            return diffusion_svg

        llm_backend = self._llm_backend(category)
        if not getattr(llm_backend, "available", False):
            self._owner.last_hybrid["reason"] = "llm_unavailable"
            LOGGER.info("hybrid_llm_svg skipped: local LLM backend did not load")
            return diffusion_svg

        llm_svg = self._generate_llm_candidate(description, questions, category)
        diffusion_score = self._score_candidate(diffusion_svg, description, questions, "diffusion")
        llm_score = self._score_candidate(llm_svg, description, questions, "llm_svg")
        selected = "diffusion"
        chosen = diffusion_svg
        # Keep the diffusion SVG unless the hybrid candidate actually scores higher.
        if llm_score > diffusion_score and self._owner._constraints.is_valid(llm_svg):
            selected = "llm_svg"
            chosen = llm_svg
        self._owner.last_hybrid = {
            "routed": True,
            "selected": selected,
            "diffusion_score": diffusion_score,
            "llm_score": llm_score,
            "category": category,
        }
        LOGGER.info(
            "hybrid_llm_svg category=%s diffusion=%.4f llm=%.4f selected=%s",
            category,
            diffusion_score,
            llm_score,
            selected,
        )
        return chosen

    def cancel_generation(self) -> None:
        cancel = getattr(self._inner, "cancel_generation", None)
        if callable(cancel):
            cancel()

    def clear_prompt_state(self) -> None:
        clearer = getattr(self._inner, "clear_prompt_state", None)
        if callable(clearer):
            clearer()

    def best_completed_svg(self, run_id: Any | None = None) -> str | None:
        getter = getattr(self._inner, "best_completed_svg", None)
        if not callable(getter):
            return None
        try:
            return getter(run_id=run_id)
        except TypeError:
            return getter()

    def begin_predict_run(self, run_id: Any) -> None:
        starter = getattr(self._inner, "begin_predict_run", None)
        if callable(starter):
            starter(run_id)
        else:
            setattr(self._inner, "_pending_run_id", run_id)

    def release(self) -> None:
        _release_object(self._inner)
        _release_object(self._llm)
        self._llm = None

    def unload(self) -> None:
        self.release()

    def _generate_llm_candidate(
        self,
        description: str,
        questions: list[dict[str, Any]] | None,
        category: str,
    ) -> str:
        try:
            backend = self._llm_backend(category)
            svg = backend.generate(description, questions=questions)
            return ensure_valid_svg(svg)
        except Exception:
            LOGGER.exception("hybrid LLM/geometric candidate failed; using offline fallback SVG")
            return ensure_valid_svg(fallback_svg_for_prompt(description, category))

    def _llm_backend(self, category: str) -> Any:
        if self._llm is None:
            from picgen.generate.llm_svg import LLMSVGBackend

            self._llm = LLMSVGBackend(weights_dir=self._owner.weights_dir, category=category)
        else:
            self._llm.category = category
        return self._llm

    def _score_candidate(
        self,
        svg: str,
        description: str,
        questions: list[dict[str, Any]] | None,
        source: str,
    ) -> float:
        from picgen.eval.score import score_item
        from picgen.generate.pipeline import combine_rerank_score

        inner = _unwrap_backend(self._inner)
        scorer = getattr(inner, "_score_svg", None)
        metrics: dict[str, Any]
        if callable(scorer):
            try:
                metrics = scorer(svg, description, questions, 0, source)
            except Exception:
                metrics = self._score_item(svg, description, questions, source)
        else:
            metrics = self._score_item(svg, description, questions, source)
        aesthetic_weight = getattr(inner, "aesthetic_weight", self._owner.aesthetic_weight)
        alignment_weight = getattr(inner, "alignment_weight", self._owner.alignment_weight)
        from picgen.generate.pipeline import conservative_view_score
        from picgen.generate.text_risk import apply_text_risk_penalty, estimate_generation_text_risk

        score = float(
            combine_rerank_score(
                metrics,
                aesthetic_weight=aesthetic_weight,
                alignment_weight=alignment_weight,
            )
        )
        if self._owner.preprocess_aware_rerank:
            score = conservative_view_score(metrics, score)
        risk = estimate_generation_text_risk(
            None,
            description=description,
            weights_dir=self._owner.weights_dir,
            svg=svg,
        )
        return float(apply_text_risk_penalty(score, float(risk.get("risk") or 0.0)))

    def _score_item(
        self,
        svg: str,
        description: str,
        questions: list[dict[str, Any]] | None,
        source: str,
    ) -> dict[str, Any]:
        from picgen.eval.score import score_item
        from picgen.generate import pipeline as pipeline_mod
        from picgen.postprocess.metric_opt import score_generation_candidate

        score_item_patched = pipeline_mod.score_item is not pipeline_mod._DEFAULT_SCORE_ITEM
        if not self._owner.paligemma_rerank and not score_item_patched:
            return score_generation_candidate(
                svg,
                description=description,
                questions=questions,
                item_id=f"hybrid-{source}",
                weights_dir=self._owner.weights_dir,
                preprocess_aware_rerank=self._owner.preprocess_aware_rerank,
            )

        kwargs: dict[str, Any] = {
            "description": description,
            "questions": questions,
            "item_id": f"hybrid-{source}",
        }
        if self._owner.preprocess_aware_rerank:
            kwargs["apply_preprocess"] = True
        try:
            return score_item(svg, **kwargs)
        except TypeError:
            kwargs.pop("apply_preprocess", None)
            return score_item(svg, **kwargs)


class Model:
    """Generate a legal SVG string for one English description."""

    def __init__(
        self,
        backend: str = "auto",
        timeout_seconds: float = 240.0,
        weights_dir: str | None = None,
        vectorizer: str = "opencv",
        *,
        steps: int | None = None,
        guidance_scale: float | None = None,
        preprocess_aware_rerank: bool = True,
        dual_vectorizer: bool = False,
        vectorizers: Sequence[str] | None = None,
        metric_opt_raster_enhance: bool = False,
        aesthetic_weight: float | None = None,
        alignment_weight: float | None = None,
        ocr_weight: float | None = None,
        time_budget_s: float | None = None,
        early_stop_score: float | None = None,
        hybrid_llm_svg: bool = False,
        paligemma_rerank: bool = False,
        **backend_kwargs: Any,
    ) -> None:
        enable_offline_mode()
        self.timeout_seconds = timeout_seconds
        self.weights_dir = weights_dir
        self.questions = backend_kwargs.get("questions")
        self.vectorizer = self._resolve_vectorizer(
            backend_kwargs.pop("vectorizer", vectorizer)
        )
        self.steps = backend_kwargs.pop("steps", steps)
        self.guidance_scale = backend_kwargs.pop("guidance_scale", guidance_scale)
        self.preprocess_aware_rerank = bool(
            backend_kwargs.pop("preprocess_aware_rerank", preprocess_aware_rerank)
        )
        self.dual_vectorizer = bool(backend_kwargs.pop("dual_vectorizer", dual_vectorizer))
        self.vectorizers = backend_kwargs.pop("vectorizers", vectorizers)
        self.metric_opt_raster_enhance = bool(
            backend_kwargs.pop("metric_opt_raster_enhance", metric_opt_raster_enhance)
        )
        self.aesthetic_weight = backend_kwargs.pop("aesthetic_weight", aesthetic_weight)
        self.alignment_weight = backend_kwargs.pop("alignment_weight", alignment_weight)
        self.ocr_weight = backend_kwargs.pop("ocr_weight", ocr_weight)
        if self.ocr_weight is None:
            self.ocr_weight = backend_kwargs.get("ocr_penalty_weight")
        self.time_budget_s = backend_kwargs.pop("time_budget_s", time_budget_s)
        if self.time_budget_s is None:
            self.time_budget_s = backend_kwargs.get("time_budget_seconds")
        self.early_stop_score = backend_kwargs.pop("early_stop_score", early_stop_score)
        self.hybrid_llm_svg = bool(backend_kwargs.pop("hybrid_llm_svg", hybrid_llm_svg))
        # Default stays off so CPU / unit-test runs never load PaliGemma 2 10B.
        self.paligemma_rerank = bool(backend_kwargs.pop("paligemma_rerank", paligemma_rerank))
        self.backend_kwargs = backend_kwargs
        self._wire_metric_opt()
        self.backend_name = self._resolve_backend(backend)
        self._backend = self._load_backend(self.backend_name)
        self._constraints = SVGConstraints()
        self.last_fallback = False
        self.last_fallback_reason = ""
        self.last_hybrid: dict[str, Any] | None = None

    def preload_reranker(self) -> bool:
        """Load PaliGemma once before the per-item predict timeout.

        ``__init__`` stays cheap: weights are loaded only when rerank is enabled
        and a caller asks to preload. Missing weights and patched unit-test
        scorers return immediately.
        """
        if not self.paligemma_rerank:
            return False
        inner = _unwrap_backend(self._backend)
        preloader = getattr(inner, "preload_reranker", None)
        if not callable(preloader):
            return False
        try:
            return bool(preloader())
        except Exception:
            LOGGER.debug("PaliGemma reranker preload skipped", exc_info=True)
            return False

    def _wire_metric_opt(self) -> None:
        metric_opt = self.backend_kwargs.get("metric_opt")
        if metric_opt is True:
            self.backend_kwargs["metric_opt"] = MetricOptConfig(
                enabled=True,
                raster_enhance=self.metric_opt_raster_enhance,
            )
            return
        if self.metric_opt_raster_enhance and isinstance(metric_opt, MetricOptConfig):
            self.backend_kwargs["metric_opt"] = replace(metric_opt, raster_enhance=True)

    def _resolve_vectorizer(self, vectorizer: str) -> str:
        name = "opencv" if vectorizer is None else str(vectorizer).strip().lower()
        if name in {"", "auto", "opencv"}:
            return "opencv"
        if name == "vtracer":
            return "vtracer"
        raise ValueError(f"Unknown vectorizer: {vectorizer}")

    def _local_llm_weights_available(self) -> bool:
        """True only when a local causal-LM snapshot exists on disk."""
        return bool(llm_svg_available(self.weights_dir))

    def _resolve_backend(self, backend: str) -> str:
        if backend == "auto":
            return "diffusion" if diffusion_available(self.weights_dir) else "template"
        return backend

    def _diffusion_kwargs(self) -> dict[str, Any]:
        kwargs = {
            key: value
            for key, value in self.backend_kwargs.items()
            if key in _DIFFUSION_BACKEND_KEYS
        }
        kwargs.setdefault("candidates", DEFAULT_DIFFUSION_CANDIDATES)
        kwargs["preprocess_aware_rerank"] = self.preprocess_aware_rerank
        kwargs["dual_vectorizer"] = self.dual_vectorizer
        if self.vectorizers is not None:
            kwargs["vectorizers"] = self.vectorizers
        if self.steps is not None:
            kwargs["steps"] = self.steps
        if self.guidance_scale is not None:
            kwargs["guidance_scale"] = self.guidance_scale
        if self.aesthetic_weight is not None:
            kwargs["aesthetic_weight"] = self.aesthetic_weight
        if self.alignment_weight is not None:
            kwargs["alignment_weight"] = self.alignment_weight
        if self.ocr_weight is not None:
            kwargs["ocr_penalty_weight"] = self.ocr_weight
        budget = self._effective_time_budget()
        if budget is not None:
            kwargs["time_budget_seconds"] = budget
        if self.early_stop_score is not None:
            kwargs["early_stop_score"] = self.early_stop_score
        kwargs["paligemma_rerank"] = bool(self.paligemma_rerank)
        if "require_paligemma_rerank" in self.backend_kwargs:
            kwargs["require_paligemma_rerank"] = bool(self.backend_kwargs["require_paligemma_rerank"])
        return kwargs

    def _load_backend(self, backend: str):
        if backend == "template":
            from picgen.generate.template import TemplateBackend

            return TemplateBackend()
        if backend == "llm":
            from picgen.generate.llm_svg import LLMSVGBackend

            kwargs = dict(self.backend_kwargs)
            return LLMSVGBackend(weights_dir=self.weights_dir, **kwargs)
        if backend == "diffusion":
            from picgen.generate.pipeline import DiffusionSvgBackend

            loaded = DiffusionSvgBackend(weights_dir=self.weights_dir, **self._diffusion_kwargs())
            if self.vectorizer == "vtracer":
                loaded = _VtracerDiffusionAdapter(loaded)
            if self.hybrid_llm_svg:
                loaded = _HybridLLMSVGAdapter(loaded, self)
            return loaded
        raise ValueError(f"Unknown backend: {backend}")

    def _effective_time_budget(self) -> float | None:
        """Return the cooperative per-prompt budget used by the diffusion pipeline.

        An explicit ``time_budget_s`` always wins so existing callers keep the
        value they passed. When it is omitted, ``timeout_seconds`` becomes the
        cooperative deadline for candidate generation.
        """
        if self.time_budget_s is not None:
            return max(0.0, float(self.time_budget_s))
        timeout = None if self.timeout_seconds is None else float(self.timeout_seconds)
        if timeout is not None and timeout > 0:
            return timeout
        return None

    def predict(self, description: str, questions: list[dict[str, Any]] | None = None) -> str:
        started = time.perf_counter()
        prompt = _coerce_description(description)
        active_questions = self.questions if questions is None else questions
        fallback = False
        fallback_reason = ""
        self.last_fallback = False
        self.last_fallback_reason = ""
        self.last_hybrid = None
        svg = DEFAULT_SVG

        run_id = f"predict-{time.time_ns()}"
        self._begin_backend_run(run_id)
        deadline = Deadline(float(self.timeout_seconds))

        def _run() -> str:
            generated = self._call_backend(prompt, active_questions)
            return ensure_valid_svg(generated)

        try:
            try:
                if self.timeout_seconds <= 0:
                    fallback = True
                    fallback_reason = "timeout"
                    LOGGER.warning(
                        "timeout_seconds=%s is non-positive; returning DEFAULT_SVG",
                        self.timeout_seconds,
                    )
                    svg = DEFAULT_SVG
                else:
                    if self.paligemma_rerank:
                        # Cold-load PaliGemma 2 10B outside generation. The
                        # singleton is reused by later generate() / Stage 2 scoring.
                        self.preload_reranker()
                    # Run CUDA / OpenCV / Cairo on the calling thread. A fresh
                    # timeout worker per prompt previously overlapped native
                    # inference after shutdown(wait=False).
                    svg = _run()
                    if deadline.expired():
                        recovered = self._best_completed_svg(run_id)
                        if recovered is not None:
                            svg = recovered
                            fallback = True
                            fallback_reason = "timeout_kept_best_candidate"
                        LOGGER.warning(
                            "predict exceeded timeout_seconds=%.3fs; keeping the finished SVG",
                            float(self.timeout_seconds),
                        )
                if not isinstance(svg, str) or not svg:
                    fallback = True
                    fallback_reason = fallback_reason or "non_str_svg"
                    svg = DEFAULT_SVG
                svg = ensure_valid_svg(svg)
            except Exception:
                fallback = True
                recovered = self._best_completed_svg(run_id)
                if recovered is not None:
                    fallback_reason = "error_kept_best_candidate"
                    LOGGER.exception(
                        "predict backend failed; using best completed candidate"
                    )
                    svg = recovered
                else:
                    fallback_reason = "error"
                    LOGGER.exception("predict raised unexpectedly; returning DEFAULT_SVG")
                    svg = DEFAULT_SVG

            kept_best = fallback_reason in {
                "timeout_kept_best_candidate",
                "error_kept_best_candidate",
            }
            self.last_fallback = bool((fallback and not kept_best) or svg == DEFAULT_SVG)
            self.last_fallback_reason = fallback_reason or ("default_svg" if svg == DEFAULT_SVG else "ok")
            elapsed = time.perf_counter() - started
            LOGGER.info(
                "predict backend=%s bytes=%s fallback=%s reason=%s elapsed=%.3fs",
                self.backend_name,
                len(svg.encode("utf-8")),
                self.last_fallback,
                self.last_fallback_reason,
                elapsed,
            )
            return svg
        finally:
            # Always drop per-prompt tensors / rasters, including timeout and
            # fallback paths, even when paligemma_rerank is disabled.
            self._cleanup_after_predict()

    def _cleanup_after_predict(self) -> None:
        """Release per-prompt caches without unloading resident model weights."""
        try:
            self._clear_backend_prompt_state()
        except Exception:
            LOGGER.debug("failed to clear backend prompt state", exc_info=True)
        try:
            from picgen.eval.aesthetic import clear_text_feature_cache

            clear_text_feature_cache()
        except Exception:
            LOGGER.debug("failed to clear CLIP text feature cache", exc_info=True)
        try:
            release_accelerator_memory()
        except Exception:
            LOGGER.debug("per-prompt accelerator cleanup failed", exc_info=True)

    def _clear_backend_prompt_state(self) -> None:
        targets = [self._backend]
        inner = _unwrap_backend(self._backend)
        if inner is not self._backend:
            targets.append(inner)
        for target in targets:
            clearer = getattr(target, "clear_prompt_state", None)
            if callable(clearer):
                try:
                    clearer()
                    continue
                except Exception:
                    LOGGER.debug("failed to clear prompt state on %s", type(target).__name__, exc_info=True)
            reset = getattr(target, "_reset_completed", None)
            if callable(reset):
                try:
                    reset()
                except Exception:
                    LOGGER.debug("failed to reset completed candidates", exc_info=True)

    def release(self) -> None:
        """Free diffusion / LLM weights and cached accelerator memory."""
        self.unload()

    def unload(self) -> None:
        """Alias for :meth:`release` that also clears CUDA caches when available."""
        backend = self._backend
        _release_object(backend)
        inner = _unwrap_backend(backend)
        if inner is not backend:
            _release_object(inner)
        diffusion = getattr(inner, "diffusion", None)
        _release_object(diffusion)
        llm = getattr(backend, "_llm", None)
        _release_object(llm)
        if hasattr(backend, "_llm"):
            backend._llm = None
        restore = getattr(inner, "_restore_diffusion_after_scoring", None)
        if callable(restore):
            try:
                restore()
            except Exception:
                LOGGER.debug("failed to restore diffusion device during unload", exc_info=True)
        release_accelerator_memory()

    def _call_backend(self, prompt: str, questions: list[dict[str, Any]] | None) -> str:
        return _call_generate(self._backend, prompt, questions)

    def _cancel_backend(self) -> None:
        cancel = getattr(self._backend, "cancel_generation", None)
        if callable(cancel):
            try:
                cancel()
            except Exception:
                LOGGER.exception("failed to cancel in-flight generation")

    def _begin_backend_run(self, run_id: Any) -> None:
        targets = [self._backend]
        inner = _unwrap_backend(self._backend)
        if inner is not self._backend:
            targets.append(inner)
        for target in targets:
            starter = getattr(target, "begin_predict_run", None)
            if callable(starter):
                try:
                    starter(run_id)
                    continue
                except Exception:
                    LOGGER.debug("failed to tag backend run_id", exc_info=True)
            if target is not None:
                setattr(target, "_pending_run_id", run_id)

    def _best_completed_svg(self, run_id: Any | None = None) -> str | None:
        getter = getattr(self._backend, "best_completed_svg", None)
        if not callable(getter):
            return None
        try:
            try:
                svg = getter(run_id=run_id)
            except TypeError:
                svg = getter()
        except Exception:
            LOGGER.exception("failed to read completed candidates")
            return None
        if isinstance(svg, str) and self._constraints.is_valid(svg):
            return svg
        return None


# Re-export availability helpers for callers that only import Model.
__all__ = ["Model", "diffusion_available", "llm_svg_available"]
