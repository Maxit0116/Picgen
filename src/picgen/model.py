"""Kaggle-compatible Model.predict interface."""

from __future__ import annotations

import inspect
import logging
import time
from typing import Any

from picgen.generate.diffusion import find_local_model_dir
from picgen.generate.llm_svg import llm_svg_available
from picgen.runtime.offline import enable_offline_mode, resolve_weights_dir
from picgen.runtime.timeout import run_with_timeout
from picgen.svg.constraints import SVGConstraints
from picgen.svg.fallback import DEFAULT_SVG
from picgen.svg.sanitize import ensure_valid_svg

LOGGER = logging.getLogger("picgen.model")

DEFAULT_DIFFUSION_CANDIDATES = 2


def diffusion_available(weights_dir: str | None = None) -> bool:
    try:
        import diffusers  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return find_local_model_dir(resolve_weights_dir(weights_dir)) is not None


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
            generate = self._inner.generate
            try:
                parameters = inspect.signature(generate).parameters
            except (TypeError, ValueError):
                parameters = {}
            if questions is not None and "questions" in parameters:
                return generate(description, questions=questions)
            return generate(description)
        finally:
            pipeline_mod.image_to_svg = original

    def cancel_generation(self) -> None:
        cancel = getattr(self._inner, "cancel_generation", None)
        if callable(cancel):
            cancel()

    def best_completed_svg(self) -> str | None:
        getter = getattr(self._inner, "best_completed_svg", None)
        if not callable(getter):
            return None
        return getter()


class Model:
    """Generate a legal SVG string for one English description."""

    def __init__(
        self,
        backend: str = "auto",
        timeout_seconds: float = 240.0,
        weights_dir: str | None = None,
        vectorizer: str = "opencv",
        **backend_kwargs: Any,
    ) -> None:
        enable_offline_mode()
        self.timeout_seconds = timeout_seconds
        self.weights_dir = weights_dir
        self.backend_kwargs = backend_kwargs
        self.questions = backend_kwargs.get("questions")
        self.vectorizer = self._resolve_vectorizer(
            backend_kwargs.pop("vectorizer", vectorizer)
        )
        self.backend_name = self._resolve_backend(backend)
        self._backend = self._load_backend(self.backend_name)
        self._constraints = SVGConstraints()

    def _resolve_vectorizer(self, vectorizer: str) -> str:
        name = "opencv" if vectorizer is None else str(vectorizer).strip().lower()
        if name in {"", "auto", "opencv"}:
            return "opencv"
        if name == "vtracer":
            return "vtracer"
        raise ValueError(f"Unknown vectorizer: {vectorizer}")

    def _resolve_backend(self, backend: str) -> str:
        if backend == "auto":
            return "diffusion" if diffusion_available(self.weights_dir) else "template"
        return backend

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

            kwargs = dict(self.backend_kwargs)
            kwargs.setdefault("candidates", DEFAULT_DIFFUSION_CANDIDATES)
            loaded = DiffusionSvgBackend(weights_dir=self.weights_dir, **kwargs)
            if self.vectorizer == "vtracer":
                return _VtracerDiffusionAdapter(loaded)
            return loaded
        raise ValueError(f"Unknown backend: {backend}")

    def predict(self, description: str, questions: list[dict[str, Any]] | None = None) -> str:
        started = time.perf_counter()
        prompt = "" if description is None else str(description)
        active_questions = self.questions if questions is None else questions
        fallback = False
        fallback_reason = ""

        def _run() -> str:
            svg = self._call_backend(prompt, active_questions)
            return ensure_valid_svg(svg)

        try:
            svg, failed = run_with_timeout(_run, self.timeout_seconds, DEFAULT_SVG)
            if failed:
                fallback = True
                self._cancel_backend()
                recovered = self._best_completed_svg()
                if recovered is not None:
                    svg = recovered
                    fallback_reason = "timeout_or_error_kept_best_candidate"
                    LOGGER.warning(
                        "predict fallback: using best completed candidate after timeout or error"
                    )
                else:
                    svg = DEFAULT_SVG
                    fallback_reason = "timeout_or_error"
                    LOGGER.warning(
                        "predict fallback: no completed legal candidate; returning DEFAULT_SVG"
                    )
            svg = ensure_valid_svg(svg)
        except Exception:
            fallback = True
            fallback_reason = "predict_exception"
            LOGGER.exception("predict raised unexpectedly; returning DEFAULT_SVG")
            svg = DEFAULT_SVG

        elapsed = time.perf_counter() - started
        LOGGER.info(
            "predict backend=%s bytes=%s fallback=%s reason=%s elapsed=%.3fs",
            self.backend_name,
            len(svg.encode("utf-8")),
            fallback or svg == DEFAULT_SVG,
            fallback_reason or "ok",
            elapsed,
        )
        return svg

    def _call_backend(self, prompt: str, questions: list[dict[str, Any]] | None) -> str:
        generate = self._backend.generate
        try:
            parameters = inspect.signature(generate).parameters
        except (TypeError, ValueError):
            parameters = {}
        if "questions" in parameters:
            return generate(prompt, questions=questions)
        return generate(prompt)

    def _cancel_backend(self) -> None:
        cancel = getattr(self._backend, "cancel_generation", None)
        if callable(cancel):
            try:
                cancel()
            except Exception:
                LOGGER.exception("failed to cancel in-flight generation")

    def _best_completed_svg(self) -> str | None:
        getter = getattr(self._backend, "best_completed_svg", None)
        if not callable(getter):
            return None
        try:
            svg = getter()
        except Exception:
            LOGGER.exception("failed to read completed candidates")
            return None
        if isinstance(svg, str) and self._constraints.is_valid(svg):
            return svg
        return None


# Re-export availability helpers for callers that only import Model.
__all__ = ["Model", "diffusion_available", "llm_svg_available"]
