"""Optional post-generation OCR guard and metric optimization."""

from picgen.postprocess.metric_opt import (
    MetricOptConfig,
    MetricOptResult,
    aesthetic_cleanup_svg,
    apply_metric_opt,
    apply_ocr_rerank_weight,
)
from picgen.postprocess.ocr_guard import (
    OcrGuardConfig,
    OcrGuardResult,
    apply_ocr_guard,
    assess_ocr_risk,
    detect_text_regions,
    rerank_priority,
    suppress_text_regions,
)

__all__ = [
    "MetricOptConfig",
    "MetricOptResult",
    "OcrGuardConfig",
    "OcrGuardResult",
    "aesthetic_cleanup_svg",
    "apply_metric_opt",
    "apply_ocr_guard",
    "apply_ocr_rerank_weight",
    "assess_ocr_risk",
    "detect_text_regions",
    "rerank_priority",
    "suppress_text_regions",
]
