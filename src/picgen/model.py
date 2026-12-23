"""Kaggle-compatible Model.predict interface."""

from __future__ import annotations

import logging
import time
from typing import Any

from picgen.generate.diffusion import find_local_model_dir
from picgen.runtime.offline import enable_offline_mode, resolve_weights_dir
from picgen.runtime.timeout import run_with_timeout
from picgen.svg.fallback import DEFAULT_SVG
from picgen.svg.sanitize import ensure_valid_svg

LOGGER = logging.getLogger("picgen.model")


def diffusion_available(weights_dir: str | None = None) -> bool:
    try:
        import diffusers  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return find_local_model_dir(resolve_weights_dir(weights_dir)) is not None


class Model:
    """Generate a legal SVG string for one English description."""

    def __init__(
        self,
        backend: str = "auto",
        timeout_seconds: float = 240.0,
        weights_dir: str | None = None,
        **backend_kwargs: Any,
    ) -> None:
        enable_offline_mode()
        self.timeout_seconds = timeout_seconds
        self.weights_dir = weights_dir
        self.backend_kwargs = backend_kwargs
        self.backend_name = self._resolve_backend(backend)
        self._backend = self._load_backend(self.backend_name)

    def _resolve_backend(self, backend: str) -> str:
        if backend == "auto":
            return "diffusion" if diffusion_available(self.weights_dir) else "template"
        return backend

    def _load_backend(self, backend: str):
        if backend == "template":
            from picgen.generate.template import TemplateBackend

            return TemplateBackend()
        if backend == "diffusion":
            from picgen.generate.pipeline import DiffusionSvgBackend

            kwargs = dict(self.backend_kwargs)
            kwargs.setdefault("candidates", 2)
            return DiffusionSvgBackend(weights_dir=self.weights_dir, **kwargs)
        raise ValueError(f"Unknown backend: {backend}")

    def predict(self, description: str) -> str:
        started = time.perf_counter()
        prompt = "" if description is None else str(description)

        def _run() -> str:
            svg = self._backend.generate(prompt)
            return ensure_valid_svg(svg)

        svg, failed = run_with_timeout(_run, self.timeout_seconds, DEFAULT_SVG)
        svg = ensure_valid_svg(svg)
        elapsed = time.perf_counter() - started
        LOGGER.info(
            "predict backend=%s bytes=%s fallback=%s elapsed=%.3fs",
            self.backend_name,
            len(svg.encode("utf-8")),
            failed or svg == DEFAULT_SVG,
            elapsed,
        )
        return svg
