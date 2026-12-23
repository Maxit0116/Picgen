"""Local evaluation helpers for SVG Image Fidelity."""

from picgen.eval.aesthetic import proxy_aesthetic_score, score_aesthetic
from picgen.eval.ocr import detect_text, ocr_penalty
from picgen.eval.score import harmonic_mean_vqa_aesthetic, score_item, score_results_dir
from picgen.eval.vqa import load_questions, score_vqa

__all__ = [
    "detect_text",
    "harmonic_mean_vqa_aesthetic",
    "load_questions",
    "ocr_penalty",
    "proxy_aesthetic_score",
    "score_aesthetic",
    "score_item",
    "score_results_dir",
    "score_vqa",
]
