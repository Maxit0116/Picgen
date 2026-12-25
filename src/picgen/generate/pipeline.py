"""End-to-end diffusion -> vectorize -> select pipeline."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import replace
from typing import Any, Iterable

from picgen.eval.score import score_item
from picgen.generate.diffusion import DiffusionBackend
from picgen.generate.text_risk import (
    DEFAULT_TEXT_RISK_PENALTY_STRENGTH,
    apply_text_risk_penalty,
    estimate_generation_text_risk,
)
from picgen.postprocess.metric_opt import (
    MetricOptConfig,
    apply_metric_opt,
    apply_ocr_rerank_weight,
    blend_rerank_views,
    enhance_raster_for_metrics,
    inspect_metric_opt_ocr,
    score_generation_view,
)
from picgen.postprocess.ocr_guard import OcrGuardConfig, apply_ocr_guard, rerank_priority
from picgen.svg.constraints import SVGConstraints
from picgen.svg.sanitize import ensure_valid_svg
from picgen.vectorize import image_to_svg
from picgen.vectorize.vtracer_backend import image_to_svg_vtracer, vtracer_available

LOGGER = logging.getLogger("picgen.generate.pipeline")
_DEFAULT_SCORE_ITEM = score_item

DEFAULT_CANDIDATES = 2


def _coerce_ocr_guard(value: OcrGuardConfig | bool | None) -> OcrGuardConfig | None:
    if value is None or value is False:
        return None
    if value is True:
        return OcrGuardConfig(enabled=True)
    if isinstance(value, OcrGuardConfig):
        return value if value.enabled else None
    raise TypeError("ocr_guard must be OcrGuardConfig, bool, or None")


def _coerce_metric_opt(value: MetricOptConfig | bool | None) -> MetricOptConfig:
    if value is None or value is False:
        return MetricOptConfig()
    if value is True:
        return MetricOptConfig(enabled=True)
    if isinstance(value, MetricOptConfig):
        return value
    raise TypeError("metric_opt must be MetricOptConfig, bool, or None")


def _normalize_vectorizer_name(name: str) -> str:
    cleaned = str(name or "").strip().lower()
    if cleaned in {"", "auto", "opencv", "cv", "contour"}:
        return "opencv"
    if cleaned in {"vtracer", "tracer"}:
        return "vtracer"
    raise ValueError(f"Unknown vectorizer: {name}")


def resolve_vectorizers(
    vectorizers: Iterable[str] | None = None,
    dual_vectorizer: bool = False,
) -> tuple[str, ...]:
    """Return the ordered vectorizer pool used for one raster candidate."""
    if vectorizers is not None:
        resolved: list[str] = []
        for name in vectorizers:
            normalized = _normalize_vectorizer_name(name)
            if normalized not in resolved:
                resolved.append(normalized)
        if not resolved:
            return ("opencv",)
        return tuple(resolved)
    if dual_vectorizer:
        return ("opencv", "vtracer")
    return ("opencv",)


def combine_rerank_score(
    metrics: dict[str, Any],
    *,
    aesthetic_weight: float | None = None,
    alignment_weight: float | None = None,
) -> float:
    """Blend aesthetic and alignment, or keep the official ``final`` score.

    When both weights are omitted, ranking stays backward compatible and uses
    ``metrics["final"]``. Setting either weight switches to a weighted average
    of CLIP/proxy aesthetic and VQA alignment (``vqa_adjusted`` when present).
    """
    final = float(metrics.get("final") or 0.0)
    if aesthetic_weight is None and alignment_weight is None:
        return final

    aesthetic = metrics.get("aesthetic")
    alignment = metrics.get("vqa_adjusted", metrics.get("vqa"))
    if aesthetic is None or alignment is None:
        return final

    a_weight = 1.0 if aesthetic_weight is None else max(0.0, float(aesthetic_weight))
    l_weight = 1.0 if alignment_weight is None else max(0.0, float(alignment_weight))
    total = a_weight + l_weight
    if total <= 0.0:
        return final
    blended = (a_weight * float(aesthetic) + l_weight * float(alignment)) / total
    return float(blended)


def conservative_view_score(metrics: dict[str, Any], base_score: float) -> float:
    """Prefer candidates that stay strong on both official preprocess views.

    Official eval scores the same SVG with preprocess OFF and ON. Dual-view
    blending can still pick a raster that looks good on the average but
    collapses on one official view. Mixing in the weaker view keeps selection
    closer to the worse of the two reported scores.
    """
    raw_view = metrics.get("raw_view") or {}
    prep_view = metrics.get("preprocessed_view") or {}
    raw_final = raw_view.get("final")
    prep_final = prep_view.get("final")
    if raw_final is None or prep_final is None:
        return float(base_score)
    weaker = min(float(raw_final), float(prep_final))
    return float(0.40 * float(base_score) + 0.60 * weaker)


class DiffusionSvgBackend:
    """Generate candidate rasters, convert them to SVG, and keep the best score."""

    def __init__(
        self,
        weights_dir: str | None = None,
        seed: int = 42,
        candidates: int = DEFAULT_CANDIDATES,
        questions: list[dict[str, Any]] | None = None,
        ocr_guard: OcrGuardConfig | bool | None = None,
        metric_opt: MetricOptConfig | bool | None = None,
        preprocess_aware_rerank: bool = True,
        aesthetic_weight: float | None = None,
        alignment_weight: float | None = None,
        ocr_penalty_weight: float | None = None,
        vectorizers: tuple[str, ...] | list[str] | None = None,
        dual_vectorizer: bool = False,
        early_stop_score: float | None = None,
        time_budget_seconds: float | None = None,
        num_candidates: int | None = None,
        paligemma_rerank: bool = False,
        text_risk_penalty: bool = False,
        text_risk_penalty_strength: float | None = None,
        **kwargs: Any,
    ) -> None:
        resolved_candidates = candidates if num_candidates is None else num_candidates
        self.candidates = max(1, int(resolved_candidates))
        self.questions = questions
        self.ocr_guard = _coerce_ocr_guard(ocr_guard)
        self.metric_opt = _coerce_metric_opt(metric_opt)
        self.preprocess_aware_rerank = bool(preprocess_aware_rerank)
        self.paligemma_rerank = bool(paligemma_rerank)
        self.text_risk_penalty = bool(text_risk_penalty)
        if text_risk_penalty_strength is None:
            self.text_risk_penalty_strength = (
                DEFAULT_TEXT_RISK_PENALTY_STRENGTH if self.text_risk_penalty else 0.0
            )
        else:
            self.text_risk_penalty_strength = max(0.0, float(text_risk_penalty_strength))
            if self.text_risk_penalty_strength > 0.0:
                self.text_risk_penalty = True
        self.aesthetic_weight = None if aesthetic_weight is None else float(aesthetic_weight)
        self.alignment_weight = None if alignment_weight is None else float(alignment_weight)
        self.ocr_penalty_weight = None if ocr_penalty_weight is None else float(ocr_penalty_weight)
        self.dual_vectorizer = bool(dual_vectorizer)
        self.vectorizers = resolve_vectorizers(vectorizers, dual_vectorizer=self.dual_vectorizer)
        self.early_stop_score = None if early_stop_score is None else float(early_stop_score)
        self.time_budget_seconds = (
            None if time_budget_seconds is None else max(0.0, float(time_budget_seconds))
        )
        self.diffusion = DiffusionBackend(
            weights_dir=weights_dir,
            seed=seed,
            candidates=self.candidates,
            **{k: v for k, v in kwargs.items() if k in {"resolution", "steps", "guidance_scale"}},
        )
        self._lock = threading.Lock()
        self._run_lock = threading.Lock()
        self._cancel = threading.Event()
        self._completed: list[tuple[int, str, float]] = []
        self._constraints = SVGConstraints()
        self.last_metric_stats: list[dict[str, Any]] = []
        self.last_rerank_stats: list[dict[str, Any]] = []

    def release(self) -> None:
        """Free the diffusion pipeline and cached GPU memory."""
        self.unload()

    def unload(self) -> None:
        """Drop loaded diffusion weights so a later generate() can reload them."""
        diffusion = getattr(self, "diffusion", None)
        releaser = getattr(diffusion, "release", None) or getattr(diffusion, "unload", None)
        if callable(releaser):
            try:
                releaser()
            except Exception:
                LOGGER.debug("failed to release diffusion backend", exc_info=True)

    def cancel_generation(self) -> None:
        """Ask an in-flight generate() to stop after the current candidate."""
        self._cancel.set()

    def best_completed_svg(self) -> str | None:
        """Return the highest-scoring legal SVG finished so far, if any."""
        with self._lock:
            if not self._completed:
                return None
            _index, svg, _score = max(self._completed, key=lambda item: item[2])
            return svg

    def generate(self, description: str, questions: list[dict[str, Any]] | None = None) -> str:
        active_questions = self.questions if questions is None else questions
        with self._run_lock:
            self._cancel.clear()
            self._reset_completed()
            self.last_metric_stats = []
            self.last_rerank_stats = []
            best_svg = None
            best_score = -1.0
            best_index = -1
            started = time.perf_counter()
            stop_reason = ""
            for index, image in self._iter_candidate_images(description, started=started):
                if self._cancel.is_set() and best_svg is not None:
                    LOGGER.info("generation cancelled after candidate=%s", best_index)
                    stop_reason = "cancelled"
                    break
                raster_best = self._process_raster_candidate(
                    index,
                    image,
                    description,
                    active_questions,
                )
                for svg, score, metrics in raster_best:
                    LOGGER.info(
                        "candidate=%s vectorizer=%s score=%.4f bytes=%s preprocess=%s",
                        index,
                        metrics.get("vectorizer"),
                        score,
                        metrics.get("svg_bytes"),
                        self.preprocess_aware_rerank,
                    )
                    if self._constraints.is_valid(svg):
                        self._record_completed(index, svg, score)
                    if score > best_score:
                        best_score = score
                        best_svg = svg
                        best_index = index
                if self._cancel.is_set():
                    LOGGER.info("generation cancelled after candidate=%s", index)
                    stop_reason = "cancelled"
                    break
                if self._should_early_stop(best_score, best_svg):
                    LOGGER.info(
                        "early stop after candidate=%s score=%.4f threshold=%.4f",
                        best_index,
                        best_score,
                        self.early_stop_score,
                    )
                    stop_reason = "early_stop"
                    break
                if self._time_budget_exhausted(started) and best_svg is not None:
                    LOGGER.info(
                        "time budget exhausted after candidate=%s budget=%.3fs",
                        best_index,
                        self.time_budget_seconds,
                    )
                    stop_reason = "time_budget"
                    break
            if best_svg is None:
                raise RuntimeError("No valid SVG candidate produced")
            LOGGER.info(
                "selected candidate=%s score=%.4f stop=%s",
                best_index,
                best_score,
                stop_reason or "complete",
            )
            return best_svg

    def _process_raster_candidate(
        self,
        index: int,
        image: Any,
        description: str,
        questions: list[dict[str, Any]] | None,
    ) -> list[tuple[str, float, dict[str, Any]]]:
        working_image = image
        if self.metric_opt.enabled and self.metric_opt.raster_enhance:
            working_image = enhance_raster_for_metrics(working_image, self.metric_opt)

        guard_report: dict[str, Any] | None = None
        if self.ocr_guard is not None:
            guarded = apply_ocr_guard(working_image, self.ocr_guard)
            guard_report = guarded.report
            if guarded.image is not None:
                working_image = guarded.image
            LOGGER.info(
                "ocr_guard candidate=%s risk=%s chars=%s resample=%s",
                index,
                guard_report.get("risk"),
                guard_report.get("detected_chars"),
                guard_report.get("needs_resample"),
            )

        results: list[tuple[str, float, dict[str, Any]]] = []
        for vectorizer in self._active_vectorizers():
            svg, score, metrics = self._process_candidate(
                index,
                working_image,
                description,
                questions,
                vectorizer=vectorizer,
                guard_report=guard_report,
            )
            results.append((svg, score, metrics))
        return results

    def _process_candidate(
        self,
        index: int,
        image: Any,
        description: str,
        questions: list[dict[str, Any]] | None,
        vectorizer: str = "opencv",
        guard_report: dict[str, Any] | None = None,
    ) -> tuple[str, float, dict[str, Any]]:
        working_image = image
        if guard_report is None and self.ocr_guard is not None:
            guarded = apply_ocr_guard(working_image, self.ocr_guard)
            guard_report = guarded.report
            if guarded.image is not None:
                working_image = guarded.image
            LOGGER.info(
                "ocr_guard candidate=%s risk=%s chars=%s resample=%s",
                index,
                guard_report.get("risk"),
                guard_report.get("detected_chars"),
                guard_report.get("needs_resample"),
            )

        svg = ensure_valid_svg(self._vectorize(working_image, vectorizer))
        metric_stats: dict[str, Any] | None = None
        if self.metric_opt.enabled:
            # Raster enhancement already ran before vectorize; keep SVG cleanup
            # from applying the same pre-vectorization pass a second time.
            svg_cfg = (
                replace(self.metric_opt, raster_enhance=False)
                if self.metric_opt.raster_enhance
                else self.metric_opt
            )
            optimized = apply_metric_opt(
                svg,
                svg_cfg,
                image=working_image,
                description=description,
            )
            svg = optimized.svg
            metric_stats = optimized.stats
            self.last_metric_stats.append(
                {"candidate": index, "vectorizer": vectorizer, **metric_stats}
            )

        metrics = self._score_svg(svg, description, questions, index, vectorizer)
        metrics["paligemma_rerank"] = self.paligemma_rerank
        score = combine_rerank_score(
            metrics,
            aesthetic_weight=self.aesthetic_weight,
            alignment_weight=self.alignment_weight,
        )
        if self.preprocess_aware_rerank:
            score = conservative_view_score(metrics, score)
        if guard_report is not None:
            score = rerank_priority(score, guard_report)
        text_report = self._maybe_text_risk(working_image, description, svg)
        if self.text_risk_penalty_strength > 0.0:
            score = apply_text_risk_penalty(
                score,
                float(text_report.get("risk") or 0.0),
                strength=self.text_risk_penalty_strength,
            )
        ocr_penalty = float(metrics.get("ocr_penalty") or 1.0)
        if self.ocr_penalty_weight is not None and float(self.ocr_penalty_weight) > 0.0:
            score = apply_ocr_rerank_weight(score, ocr_penalty, self.ocr_penalty_weight)
        if self.metric_opt.enabled and float(self.metric_opt.rerank_weight_ocr) > 0.0:
            ocr_info = inspect_metric_opt_ocr(svg, self.metric_opt)
            penalty = float(ocr_info.get("penalty") or metrics.get("ocr_penalty") or 1.0)
            score = apply_ocr_rerank_weight(score, penalty, self.metric_opt.rerank_weight_ocr)
            if metric_stats is not None:
                metric_stats["rerank_penalty"] = penalty
                metric_stats["rerank_score"] = score
        metrics = dict(metrics)
        metrics["vectorizer"] = vectorizer
        metrics["rerank_score"] = score
        metrics["preprocess_aware_rerank"] = self.preprocess_aware_rerank
        self.last_rerank_stats.append(
            {
                "candidate": index,
                "vectorizer": vectorizer,
                "score": score,
                "final": metrics.get("final"),
                "aesthetic": metrics.get("aesthetic"),
                "vqa": metrics.get("vqa"),
                "vqa_adjusted": metrics.get("vqa_adjusted"),
                "ocr_penalty": metrics.get("ocr_penalty"),
                "apply_preprocess": bool(metrics.get("apply_preprocess")),
                "svg_bytes": metrics.get("svg_bytes"),
                "rerank_backend": metrics.get("rerank_backend"),
                "dual_view": bool(metrics.get("dual_view")),
                "text_risk": text_report.get("risk"),
                "text_risk_source": text_report.get("source"),
            }
        )
        metrics["text_risk"] = text_report.get("risk")
        return svg, score, metrics

    def _text_risk_enabled(self) -> bool:
        return bool(self.text_risk_penalty) and float(self.text_risk_penalty_strength) > 0.0

    def _maybe_text_risk(self, image: Any, description: str, svg: str) -> dict[str, Any]:
        """Estimate watermark risk at most once per candidate, and only when opted in."""
        if not self._text_risk_enabled():
            return {"risk": 0.0, "source": "disabled"}
        return estimate_generation_text_risk(
            image,
            description=description,
            weights_dir=getattr(self.diffusion, "weights_dir", None),
            svg=svg,
        )

    def _score_item_overridden(self) -> bool:
        return score_item is not _DEFAULT_SCORE_ITEM

    def _call_score_item(
        self,
        svg: str,
        description: str,
        questions: list[dict[str, Any]] | None,
        item_id: str,
        apply_preprocess: bool,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "description": description,
            "questions": questions,
            "item_id": item_id,
            "apply_preprocess": bool(apply_preprocess),
        }
        try:
            return score_item(svg, **kwargs)
        except TypeError:
            # Older test doubles may not accept apply_preprocess.
            kwargs.pop("apply_preprocess", None)
            return score_item(svg, **kwargs)

    def _score_view(
        self,
        svg: str,
        description: str,
        questions: list[dict[str, Any]] | None,
        item_id: str,
        apply_preprocess: bool,
    ) -> dict[str, Any]:
        if self._score_item_overridden() or self.paligemma_rerank:
            metrics = self._call_score_item(svg, description, questions, item_id, apply_preprocess)
            metrics = dict(metrics)
            metrics.setdefault("apply_preprocess", bool(apply_preprocess))
            metrics.setdefault(
                "rerank_backend",
                "paligemma" if self.paligemma_rerank and not self._score_item_overridden() else "score_item",
            )
            return metrics
        weights_dir = getattr(self.diffusion, "weights_dir", None)
        return score_generation_view(
            svg,
            description=description,
            questions=questions,
            item_id=item_id,
            weights_dir=weights_dir,
            apply_preprocess=apply_preprocess,
        )

    def _score_svg(
        self,
        svg: str,
        description: str,
        questions: list[dict[str, Any]] | None,
        index: int,
        vectorizer: str,
    ) -> dict[str, Any]:
        item_id = f"cand{index}" if vectorizer == "opencv" else f"cand{index}-{vectorizer}"
        if not self.preprocess_aware_rerank:
            return self._score_view(svg, description, questions, item_id, apply_preprocess=False)
        raw = self._score_view(svg, description, questions, item_id, apply_preprocess=False)
        preprocessed = self._score_view(svg, description, questions, item_id, apply_preprocess=True)
        return blend_rerank_views(raw, preprocessed)

    def _vectorize(self, image: Any, vectorizer: str) -> str:
        if vectorizer == "vtracer":
            return image_to_svg_vtracer(image)
        return image_to_svg(image)

    def _active_vectorizers(self) -> tuple[str, ...]:
        active: list[str] = []
        for name in self.vectorizers:
            if name == "vtracer" and not vtracer_available():
                if "opencv" in self.vectorizers or "opencv" in active:
                    LOGGER.info("vtracer unavailable; skipping duplicate OpenCV fallback")
                    continue
            if name not in active:
                active.append(name)
        return tuple(active) or ("opencv",)

    def _iter_candidate_images(self, description: str, started: float | None = None):
        """Yield rasters one candidate at a time so timeouts can keep finished SVGs."""
        diffusion = self.diffusion
        can_step = all(hasattr(diffusion, attr) for attr in ("generate_candidates", "candidates", "seed"))
        if not can_step:
            images = diffusion.generate_candidates(description)
            for index, image in enumerate(images):
                if self._cancel.is_set() and index > 0:
                    break
                if index > 0 and started is not None and self._time_budget_exhausted(started):
                    break
                yield index, image
            return

        original_candidates = diffusion.candidates
        original_seed = diffusion.seed
        try:
            for index in range(self.candidates):
                if self._cancel.is_set() and index > 0:
                    break
                if index > 0 and started is not None and self._time_budget_exhausted(started):
                    LOGGER.info(
                        "time budget exhausted before candidate=%s budget=%.3fs",
                        index,
                        self.time_budget_seconds,
                    )
                    break
                diffusion.candidates = 1
                diffusion.seed = int(original_seed) + index
                images = diffusion.generate_candidates(description)
                if images:
                    yield index, images[0]
        finally:
            diffusion.candidates = original_candidates
            diffusion.seed = original_seed

    def _should_early_stop(self, best_score: float, best_svg: str | None) -> bool:
        if self.early_stop_score is None or best_svg is None:
            return False
        return float(best_score) >= float(self.early_stop_score)

    def _time_budget_exhausted(self, started: float) -> bool:
        if self.time_budget_seconds is None:
            return False
        return (time.perf_counter() - started) >= float(self.time_budget_seconds)

    def _reset_completed(self) -> None:
        with self._lock:
            self._completed = []

    def _record_completed(self, index: int, svg: str, score: float) -> None:
        with self._lock:
            self._completed.append((index, svg, score))
