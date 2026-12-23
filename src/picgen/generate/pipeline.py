"""End-to-end diffusion -> vectorize -> select pipeline."""

from __future__ import annotations

import logging
import threading
from typing import Any

from picgen.eval.score import score_item
from picgen.generate.diffusion import DiffusionBackend
from picgen.svg.constraints import SVGConstraints
from picgen.svg.sanitize import ensure_valid_svg
from picgen.vectorize import image_to_svg

LOGGER = logging.getLogger("picgen.generate.pipeline")

DEFAULT_CANDIDATES = 2


class DiffusionSvgBackend:
    """Generate candidate rasters, convert them to SVG, and keep the best score."""

    def __init__(
        self,
        weights_dir: str | None = None,
        seed: int = 42,
        candidates: int = DEFAULT_CANDIDATES,
        questions: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> None:
        self.candidates = max(1, int(candidates))
        self.questions = questions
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
            best_svg = None
            best_score = -1.0
            best_index = -1
            for index, image in self._iter_candidate_images(description):
                if self._cancel.is_set() and best_svg is not None:
                    LOGGER.info("generation cancelled after candidate=%s", best_index)
                    break
                svg = ensure_valid_svg(image_to_svg(image))
                metrics = score_item(
                    svg,
                    description=description,
                    questions=active_questions,
                    item_id=f"cand{index}",
                )
                score = float(metrics.get("final") or 0.0)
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
