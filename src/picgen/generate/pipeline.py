"""End-to-end diffusion -> vectorize -> select pipeline."""

from __future__ import annotations

import logging
from typing import Any

from picgen.eval.score import score_item
from picgen.generate.diffusion import DiffusionBackend
from picgen.svg.sanitize import ensure_valid_svg
from picgen.vectorize import image_to_svg

LOGGER = logging.getLogger("picgen.generate.pipeline")


class DiffusionSvgBackend:
    """Generate candidate rasters, convert them to SVG, and keep the best score."""

    def __init__(
        self,
        weights_dir: str | None = None,
        seed: int = 42,
        candidates: int = 2,
        **kwargs: Any,
    ) -> None:
        self.candidates = max(1, int(candidates))
        self.diffusion = DiffusionBackend(
            weights_dir=weights_dir,
            seed=seed,
            candidates=self.candidates,
            **{k: v for k, v in kwargs.items() if k in {"resolution", "steps", "guidance_scale"}},
        )

    def generate(self, description: str) -> str:
        images = self.diffusion.generate_candidates(description)
        best_svg = None
        best_score = -1.0
        for index, image in enumerate(images):
            svg = ensure_valid_svg(image_to_svg(image))
            metrics = score_item(svg, description=description, item_id=f"cand{index}")
            score = float(metrics.get("final") or 0.0)
            LOGGER.info("candidate=%s score=%.4f bytes=%s", index, score, metrics.get("svg_bytes"))
            if score > best_score:
                best_score = score
                best_svg = svg
        if best_svg is None:
            raise RuntimeError("No valid SVG candidate produced")
        return best_svg
