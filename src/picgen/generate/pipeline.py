"""End-to-end diffusion -> vectorize -> select pipeline."""

from __future__ import annotations

import logging
import threading
from typing import Any

from picgen.eval.score import score_item
from picgen.generate.diffusion import DiffusionBackend
from picgen.postprocess.metric_opt import (
    MetricOptConfig,
    apply_metric_opt,
    apply_ocr_rerank_weight,
    inspect_metric_opt_ocr,
)
from picgen.postprocess.ocr_guard import OcrGuardConfig, apply_ocr_guard, rerank_priority
from picgen.svg.constraints import SVGConstraints
from picgen.svg.sanitize import ensure_valid_svg
from picgen.vectorize import image_to_svg

LOGGER = logging.getLogger("picgen.generate.pipeline")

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
        **kwargs: Any,
    ) -> None:
        self.candidates = max(1, int(candidates))
        self.questions = questions
        self.ocr_guard = _coerce_ocr_guard(ocr_guard)
        self.metric_opt = _coerce_metric_opt(metric_opt)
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
            best_svg = None
            best_score = -1.0
            best_index = -1
            for index, image in self._iter_candidate_images(description):
                if self._cancel.is_set() and best_svg is not None:
                    LOGGER.info("generation cancelled after candidate=%s", best_index)
                    break
                svg, score, metrics = self._process_candidate(
                    index,
                    image,
                    description,
                    active_questions,
                )
                LOGGER.info("candidate=%s score=%.4f bytes=%s", index, score, metrics.get("svg_bytes"))
                if self._constraints.is_valid(svg):
                    self._record_completed(index, svg, score)
                if score > best_score:
                    best_score = score
                    best_svg = svg
                    best_index = index
                if self._cancel.is_set():
                    LOGGER.info("generation cancelled after candidate=%s", index)
                    break
            if best_svg is None:
                raise RuntimeError("No valid SVG candidate produced")
            LOGGER.info("selected candidate=%s score=%.4f", best_index, best_score)
            return best_svg

    def _process_candidate(
        self,
        index: int,
        image: Any,
        description: str,
        questions: list[dict[str, Any]] | None,
    ) -> tuple[str, float, dict[str, Any]]:
        working_image = image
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

        svg = ensure_valid_svg(image_to_svg(working_image))
        metric_stats: dict[str, Any] | None = None
        if self.metric_opt.enabled:
            optimized = apply_metric_opt(
                svg,
                self.metric_opt,
                image=working_image,
                description=description,
            )
            svg = optimized.svg
            metric_stats = optimized.stats
            self.last_metric_stats.append({"candidate": index, **metric_stats})

        metrics = score_item(
            svg,
            description=description,
            questions=questions,
            item_id=f"cand{index}",
        )
        score = float(metrics.get("final") or 0.0)
        if guard_report is not None:
            score = rerank_priority(score, guard_report)
        if self.metric_opt.enabled and float(self.metric_opt.rerank_weight_ocr) > 0.0:
            ocr_info = inspect_metric_opt_ocr(svg, self.metric_opt)
            penalty = float(ocr_info.get("penalty") or metrics.get("ocr_penalty") or 1.0)
            score = apply_ocr_rerank_weight(score, penalty, self.metric_opt.rerank_weight_ocr)
            if metric_stats is not None:
                metric_stats["rerank_penalty"] = penalty
                metric_stats["rerank_score"] = score
        return svg, score, metrics

    def _iter_candidate_images(self, description: str):
        """Yield rasters one candidate at a time so timeouts can keep finished SVGs."""
        diffusion = self.diffusion
        can_step = all(hasattr(diffusion, attr) for attr in ("generate_candidates", "candidates", "seed"))
        if not can_step:
            images = diffusion.generate_candidates(description)
            for index, image in enumerate(images):
                if self._cancel.is_set() and index > 0:
                    break
                yield index, image
            return

        original_candidates = diffusion.candidates
        original_seed = diffusion.seed
        try:
            for index in range(self.candidates):
                if self._cancel.is_set() and index > 0:
                    break
                diffusion.candidates = 1
                diffusion.seed = int(original_seed) + index
                images = diffusion.generate_candidates(description)
                if images:
                    yield index, images[0]
        finally:
            diffusion.candidates = original_candidates
            diffusion.seed = original_seed

    def _reset_completed(self) -> None:
        with self._lock:
            self._completed = []

    def _record_completed(self, index: int, svg: str, score: float) -> None:
        with self._lock:
            self._completed.append((index, svg, score))
