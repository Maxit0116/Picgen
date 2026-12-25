"""Raster-to-SVG conversion."""

from picgen.vectorize.artifacts import (
    estimate_text_artifact_risk,
    estimate_text_artifact_risk_image,
    suppress_text_overlays,
)
from picgen.vectorize.contour import Polygon, extract_polygons
from picgen.vectorize.quantize import quantize_image
from picgen.vectorize.to_svg import image_to_svg, polygons_to_svg

__all__ = [
    "Polygon",
    "estimate_text_artifact_risk",
    "estimate_text_artifact_risk_image",
    "extract_polygons",
    "image_to_svg",
    "polygons_to_svg",
    "quantize_image",
    "suppress_text_overlays",
]
