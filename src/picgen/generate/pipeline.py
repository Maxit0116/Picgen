"""End-to-end diffusion -> vectorize -> select pipeline."""

from __future__ import annotations

import gc
import inspect
import logging
import re
import threading
import time
from dataclasses import replace
from typing import Any, Iterable

from pathlib import Path

from picgen.eval.score import score_item
from picgen.generate.diffusion import DiffusionBackend, cleanup_cuda_memory
from picgen.generate.prompts import classify_category
from picgen.generate.text_risk import (
    DEFAULT_TEXT_RISK_PENALTY_STRENGTH,
    apply_text_risk_penalty,
    estimate_generation_text_risk,
)
from picgen.runtime.offline import candidate_weight_roots, looks_like_model_snapshot
from picgen.postprocess.metric_opt import (
    MetricOptConfig,
    apply_metric_opt,
    apply_ocr_rerank_weight,
    blend_rerank_views,
    enhance_raster_for_metrics,
    inspect_metric_opt_ocr,
    score_generation_candidate,
    score_generation_view,
)
from picgen.postprocess.ocr_guard import OcrGuardConfig, apply_ocr_guard, rerank_priority
from picgen.svg.constraints import SVGConstraints
from picgen.svg.sanitize import ensure_valid_svg
from picgen.vectorize import image_to_svg, suppress_text_overlays
from picgen.vectorize.vtracer_backend import image_to_svg_vtracer, vtracer_available

LOGGER = logging.getLogger("picgen.generate.pipeline")
_DEFAULT_SCORE_ITEM = score_item

DEFAULT_CANDIDATES = 2
OCR_HALLUCINATION_CHAR_LIMIT = 4
OCR_HALLUCINATION_PENALTY_FLOOR = 0.99
# Round 6 stopped Stage 2 after 2 candidates whenever candidates > 4 and the
# first OCR-clean dual-view score reached 0.70. Official c6 then recorded
# candidates_total=2 on 6/15 prompts. Round 7 scores every generated candidate.
PALIGEMMA_EVAL_ALL_CANDIDATES_MAX = 8
# When every scored candidate stays OCR-dirty, generate this many extra seeds.
# Round 7 c6 recovered holdout d4b02f from candidate index 4; c4 never drew
# that seed, so a dirty-only retry can reach later rasters without changing
# OCR-clean official items.
OCR_RECOVERY_EXTRA_CANDIDATES = 2
VECTORIZE_OCR_PERTURBATIONS: tuple[dict[str, Any], ...] = (
    {"n_colors": 8, "epsilon_ratio": 0.011},
    {"n_colors": 8},
    {"n_colors": 6, "suppress_overlays": True},
)
# Richer traces of the Stage-2 winner raster. Each profile stays inside the
# 10,000-byte SVG cap; a variant is kept only when real dual-view scoring
# improves the official OFF/ON selection key.
VECTORIZE_AESTHETIC_PROFILES: tuple[dict[str, Any], ...] = (
    {"n_colors": 8, "epsilon_ratio": 0.0056},
    {"n_colors": 10, "epsilon_ratio": 0.0056, "min_area": 28.0},
    {"n_colors": 8, "epsilon_ratio": 0.0048, "smooth": True},
    {"n_colors": 10, "epsilon_ratio": 0.008},
)
# Abstract winners stay on compact masses. Round 9 dense 8–10 color traces
# filled b679e3 to 9965 bytes and dropped official aesthetic.
VECTORIZE_ABSTRACT_PROFILES: tuple[dict[str, Any], ...] = (
    {"n_colors": 6, "epsilon_ratio": 0.011, "compact_masses": True},
    {"n_colors": 6, "epsilon_ratio": 0.008, "min_area": 80.0, "compact_masses": True},
    {"n_colors": 5, "epsilon_ratio": 0.011, "compact_masses": True},
    {"n_colors": 6, "epsilon_ratio": 0.008, "smooth": True, "compact_masses": True},
)
AESTHETIC_REFINEMENT_MAX_PROFILES = 4
AESTHETIC_REFINEMENT_MAX_SECONDS = 40.0
AESTHETIC_REFINEMENT_RUNNER_UP_MARGIN = 0.012
AESTHETIC_REFINEMENT_RUNNER_UP_PROFILES = 4
AESTHETIC_REFINEMENT_MAX_BYTES = 10000
AESTHETIC_REFINEMENT_MAX_DROP = 0.004
ABSTRACT_AESTHETIC_GAP = 0.018
ABSTRACT_FINAL_SLACK = 0.08
ABSTRACT_FINAL_FLOOR = 0.66
ABSTRACT_NEAR_TIE_FINAL = 0.004
VQA_COLLAPSE_CEILING = 0.28
VQA_RECOVERY_MARGIN = 0.18
STAGE1_COMPLETED_TIER = 0
STAGE2_DIRTY_COMPLETED_TIER = 1
STAGE2_CLEAN_COMPLETED_TIER = 2
_WATERMARK_OCR_RE = re.compile(
    r"(@[\w.]+|https?://|www\.|\.com\b|instagram|shutterstock|getty|unsplash|art_of_)",
    re.IGNORECASE,
)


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


def _candidate_failed(metrics: dict[str, Any] | None) -> bool:
    if not isinstance(metrics, dict):
        return False
    reason = metrics.get("fail_reason")
    if reason:
        return True
    raw = metrics.get("raw_view") if isinstance(metrics.get("raw_view"), dict) else {}
    preprocessed = (
        metrics.get("preprocessed_view") if isinstance(metrics.get("preprocessed_view"), dict) else {}
    )
    return bool(raw.get("fail_reason") or preprocessed.get("fail_reason"))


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


def ocr_text_looks_like_watermark(text: Any) -> bool:
    """True when OCR text looks like a handle, URL, or stock watermark."""
    value = str(text or "").strip()
    if not value:
        return False
    return bool(_WATERMARK_OCR_RE.search(value))


def ocr_metrics_are_dirty(metrics: dict[str, Any] | None) -> bool:
    """True when PaliGemma OCR looks like a hallucination on this view."""
    payload = metrics or {}
    if payload.get("probe_failed"):
        return True
    chars = int(payload.get("ocr_chars") or 0)
    penalty_raw = payload.get("ocr_penalty")
    penalty = 1.0 if penalty_raw is None else float(penalty_raw)
    text = payload.get("ocr_text", payload.get("text"))
    return (
        chars > OCR_HALLUCINATION_CHAR_LIMIT
        or penalty < OCR_HALLUCINATION_PENALTY_FLOOR
        or ocr_text_looks_like_watermark(text)
    )


def dual_view_ocr_clean(
    raw: dict[str, Any] | None,
    preprocessed: dict[str, Any] | None,
) -> bool:
    """A candidate is OCR-clean only when both official views stay clean."""
    return not ocr_metrics_are_dirty(raw) and not ocr_metrics_are_dirty(preprocessed)


def paligemma_rank_key(ocr_clean: bool, score: float, stage1_score: float = 0.0) -> tuple[int, float, float]:
    """OCR-clean dual-view candidates always outrank OCR-dirty ones."""
    return (1 if ocr_clean else 0, float(score), float(stage1_score))


def official_view_finals(
    raw: dict[str, Any] | None,
    preprocessed: dict[str, Any] | None,
) -> tuple[float | None, float | None]:
    """Return the official preprocess-OFF and preprocess-ON finals when present."""
    raw_final = (raw or {}).get("final")
    prep_final = (preprocessed or {}).get("final")
    off = None if raw_final is None else float(raw_final)
    on = None if prep_final is None else float(prep_final)
    return off, on


def official_mean_final(
    raw: dict[str, Any] | None,
    preprocessed: dict[str, Any] | None,
) -> float | None:
    """Average the two official view finals that Kaggle eval reports separately."""
    final_off, final_on = official_view_finals(raw, preprocessed)
    if final_off is None or final_on is None:
        return None
    return float(0.5 * final_off + 0.5 * final_on)


def candidate_view_aesthetic(item: dict[str, Any]) -> float:
    """Mean official-view aesthetic, falling back to blended metrics."""
    raw = item.get("raw_view") or {}
    preprocessed = item.get("preprocessed_view") or {}
    raw_aes = raw.get("aesthetic")
    prep_aes = preprocessed.get("aesthetic")
    if raw_aes is not None and prep_aes is not None:
        return float(0.5 * float(raw_aes) + 0.5 * float(prep_aes))
    metrics = item.get("metrics") if isinstance(item.get("metrics"), dict) else item
    if isinstance(metrics, dict) and metrics.get("aesthetic") is not None:
        return float(metrics["aesthetic"])
    if raw_aes is not None:
        return float(raw_aes)
    if prep_aes is not None:
        return float(prep_aes)
    return 0.0


def _candidate_view_metric(item: dict[str, Any], key: str) -> float | None:
    raw = item.get("raw_view") or {}
    preprocessed = item.get("preprocessed_view") or {}
    raw_value = raw.get(key)
    prep_value = preprocessed.get(key)
    if raw_value is not None and prep_value is not None:
        return float(0.5 * float(raw_value) + 0.5 * float(prep_value))
    metrics = item.get("metrics") if isinstance(item.get("metrics"), dict) else item
    if isinstance(metrics, dict) and metrics.get(key) is not None:
        return float(metrics[key])
    if raw_value is not None:
        return float(raw_value)
    if prep_value is not None:
        return float(prep_value)
    return None


def candidate_view_vqa(item: dict[str, Any]) -> float:
    """Mean official-view VQA, preferring OCR-adjusted scores when present."""
    adjusted = _candidate_view_metric(item, "vqa_adjusted")
    if adjusted is not None:
        return float(adjusted)
    raw_vqa = _candidate_view_metric(item, "vqa")
    if raw_vqa is not None:
        return float(raw_vqa)
    final = official_mean_final(item.get("raw_view"), item.get("preprocessed_view"))
    if final is not None:
        return float(final)
    return float(item.get("score") or 0.0)


def _candidate_mean_final(item: dict[str, Any]) -> float:
    final = official_mean_final(item.get("raw_view"), item.get("preprocessed_view"))
    if final is None:
        return float(item.get("score") or 0.0)
    return float(final)


def recover_abstract_aesthetic_winner(
    evaluated: list[dict[str, Any]],
    winner: dict[str, Any],
    description: str,
) -> dict[str, Any]:
    """Keep a prettier OCR-clean abstract candidate when VQA-only ranking collapses aesthetic.

    Round 9 ranked Stage 2 by official OFF/ON finals. On b679e3 that kept
    candidate 7 plus a dense refinement (aesthetic ~0.44) over a cleaner
    candidate near 0.51. Abstract recovery switches only when another
    OCR-clean SVG is clearly prettier and its official mean final stays
    within a slack of the VQA winner and above a floor.
    """
    if classify_category(description) != "abstract":
        return winner
    if not winner.get("ocr_clean"):
        return winner
    winner_aes = candidate_view_aesthetic(winner)
    winner_final = official_mean_final(winner.get("raw_view"), winner.get("preprocessed_view"))
    if winner_final is None:
        winner_final = float(winner.get("score") or 0.0)
    floor = max(ABSTRACT_FINAL_FLOOR, float(winner_final) - ABSTRACT_FINAL_SLACK)
    eligible: list[dict[str, Any]] = []
    for item in evaluated:
        if not item.get("ocr_clean"):
            continue
        final = official_mean_final(item.get("raw_view"), item.get("preprocessed_view"))
        if final is None:
            final = float(item.get("score") or 0.0)
        if candidate_view_aesthetic(item) + 1e-9 < winner_aes + ABSTRACT_AESTHETIC_GAP:
            continue
        if float(final) + 1e-9 < floor:
            continue
        eligible.append(item)
    if not eligible:
        return winner
    return max(
        eligible,
        key=lambda item: (
            candidate_view_aesthetic(item),
            official_mean_final(item.get("raw_view"), item.get("preprocessed_view")) or 0.0,
            paligemma_selection_key(item),
        ),
    )


def recover_abstract_near_tie_winner(
    evaluated: list[dict[str, Any]],
    winner: dict[str, Any],
    description: str,
) -> dict[str, Any]:
    """On abstract near-ties, keep the prettier OCR-clean SVG.

    Extra c8 candidates can beat a better-refinable abstract raster by a few
    thousandths of unrefined Stage-2 final. When official mean finals sit
    inside ``ABSTRACT_NEAR_TIE_FINAL``, aesthetic decides instead of the
    narrow VQA edge.
    """
    if classify_category(description) != "abstract":
        return winner
    if not winner.get("ocr_clean"):
        return winner
    winner_final = _candidate_mean_final(winner)
    winner_aes = candidate_view_aesthetic(winner)
    floor = max(ABSTRACT_FINAL_FLOOR, float(winner_final) - ABSTRACT_FINAL_SLACK)
    eligible: list[dict[str, Any]] = []
    for item in evaluated:
        if not item.get("ocr_clean"):
            continue
        final = _candidate_mean_final(item)
        if abs(float(final) - float(winner_final)) > ABSTRACT_NEAR_TIE_FINAL + 1e-9:
            continue
        if float(final) + 1e-9 < floor:
            continue
        if candidate_view_aesthetic(item) + 1e-9 < winner_aes:
            continue
        eligible.append(item)
    if not eligible:
        return winner
    return max(
        eligible,
        key=lambda item: (
            candidate_view_aesthetic(item),
            _candidate_mean_final(item),
            paligemma_selection_key(item),
        ),
    )


def recover_vqa_collapse_winner(
    evaluated: list[dict[str, Any]],
    winner: dict[str, Any],
) -> dict[str, Any]:
    """Replace a VQA-collapsed winner when another OCR-clean SVG still matches.

    Extra candidates can look acceptable to CLIP or aesthetic scoring while
    official VQA falls through the floor. If the current winner's dual-view
    VQA is collapsed and another OCR-clean candidate is clearly aligned, keep
    the aligned SVG.
    """
    if not winner.get("ocr_clean"):
        return winner
    winner_vqa = candidate_view_vqa(winner)
    if winner_vqa + 1e-9 >= VQA_COLLAPSE_CEILING:
        return winner
    eligible: list[dict[str, Any]] = []
    for item in evaluated:
        if not item.get("ocr_clean"):
            continue
        if candidate_view_vqa(item) + 1e-9 < winner_vqa + VQA_RECOVERY_MARGIN:
            continue
        eligible.append(item)
    if not eligible:
        return winner
    return max(eligible, key=paligemma_selection_key)


def select_stage2_winner(
    evaluated: list[dict[str, Any]],
    description: str,
) -> dict[str, Any]:
    """Rank Stage-2 candidates, then apply abstract and VQA recovery."""
    usable = [item for item in evaluated if not _candidate_failed(item) and not _candidate_failed(item.get("metrics"))]
    pool = usable or evaluated
    winner = max(pool, key=paligemma_selection_key)
    winner = recover_abstract_aesthetic_winner(pool, winner, description)
    winner = recover_abstract_near_tie_winner(pool, winner, description)
    winner = recover_vqa_collapse_winner(pool, winner)
    return winner


def paligemma_selection_key(item: dict[str, Any]) -> tuple[int, float, float, float, float]:
    """Rank Stage-2 candidates by OCR safety, then official OFF/ON finals.

    Round 6 stored ``blend_rerank_views`` ``final`` on each row but selected with
    ``dual_view_selection_score``. That mismatch could keep a candidate whose
    recorded blended final was lower than another evaluated candidate. Ranking
    by the official-view mean, then the weaker view, then aesthetic, matches
    the two reported eval scores more closely.
    """
    raw = item.get("raw_view") or {}
    preprocessed = item.get("preprocessed_view") or {}
    mean_final = official_mean_final(raw, preprocessed)
    final_off, final_on = official_view_finals(raw, preprocessed)
    weaker = 0.0
    if final_off is not None and final_on is not None:
        weaker = min(final_off, final_on)
    metrics = item.get("metrics") if isinstance(item.get("metrics"), dict) else item
    aesthetic = metrics.get("aesthetic") if isinstance(metrics, dict) else None
    score = mean_final if mean_final is not None else float(item.get("score") or 0.0)
    return (
        1 if item.get("ocr_clean") else 0,
        float(score),
        float(weaker),
        0.0 if aesthetic is None else float(aesthetic),
        float(item.get("stage1_score") or 0.0),
    )


def dual_view_selection_score(
    raw: dict[str, Any] | None,
    preprocessed: dict[str, Any] | None,
) -> float | None:
    """Rank OCR-clean candidates by balanced OFF/ON official-view finals.

    ``0.5 * min(final_off, final_on) + 0.5 * mean(final_off, final_on)`` prefers
    a candidate that stays strong on both views over one that collapses after
    official preprocessing.
    """
    raw_final = (raw or {}).get("final")
    prep_final = (preprocessed or {}).get("final")
    if raw_final is None or prep_final is None:
        return None
    final_off = float(raw_final)
    final_on = float(prep_final)
    weaker = min(final_off, final_on)
    average = 0.5 * final_off + 0.5 * final_on
    return float(0.5 * weaker + 0.5 * average)


def resolve_scorer_weights_dir(diffusion: Any) -> str | None:
    """Return a shared weights root for CLIP / PaliGemma, never a snapshot folder.

    ``DiffusionBackend.weights_root`` is often the diffusion snapshot itself
    (for example ``/tmp/weights/sd-turbo``). Passing that folder as the exclusive
    scorer ``weights_dir`` hides sibling CLIP weights and Kaggle-mounted
    PaliGemma. Prefer an explicit shared ``weights_dir`` when it is not a
    snapshot; otherwise return ``None`` so ``candidate_weight_roots()`` can use
    ``PICGEN_WEIGHTS``, ``/tmp/weights``, and Kaggle mounts.
    """
    for attr in ("weights_dir", "weights_root"):
        value = getattr(diffusion, attr, None)
        if value is None or value == "":
            continue
        path = Path(value)
        if looks_like_model_snapshot(path):
            parent = path.parent
            if parent != path and not looks_like_model_snapshot(parent):
                return str(parent)
            continue
        return str(path)
    return None


def _normalize_ocr_source(value: Any) -> str:
    source = str(value or "").strip().lower()
    if source == "paligemma":
        return "paligemma"
    if source in {"heuristic", "proxy"}:
        return "heuristic"
    return "none"


def _paligemma_bundle_loaded(bundle: Any) -> bool:
    return isinstance(bundle, dict) and bundle.get("model") is not None


def _close_pil_image(image: Any) -> None:
    closer = getattr(image, "close", None)
    if not callable(closer):
        return
    try:
        closer()
    except Exception:
        LOGGER.debug("failed to close raster image", exc_info=True)


def _clip_bundle_loaded() -> bool:
    try:
        from picgen.eval.aesthetic import _MODEL_CACHE
    except Exception:
        return False
    return any(
        isinstance(value, dict) and value.get("clip_model") is not None
        for value in _MODEL_CACHE.values()
    )


def _empty_rerank_summary() -> dict[str, Any]:
    return {
        "paligemma_rerank_enabled": False,
        "paligemma_loaded": False,
        "clip_loaded": False,
        "ocr_source": "none",
        "selected_candidate_index": -1,
        "selected_perturbed": False,
        "candidates_total": 0,
        "candidates_clean": 0,
        "selected_ocr_raw_chars": 0,
        "selected_ocr_pre_chars": 0,
        "selected_final_off": None,
        "selected_final_on": None,
        "refinement_tried": 0,
        "refinement_kept": False,
    }


class _RerankStats(list):
    """Per-candidate rerank rows plus generate()-level summary fields."""

    def __init__(
        self,
        rows: list[dict[str, Any]] | None = None,
        summary: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(rows or [])
        self.summary = dict(summary or _empty_rerank_summary())
        for key, value in self.summary.items():
            setattr(self, key, value)

    def __getitem__(self, key):  # type: ignore[override]
        if isinstance(key, str):
            return self.summary[key]
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        return self.summary.get(key, default)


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
        require_paligemma_rerank: bool = False,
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
        self.require_paligemma_rerank = bool(require_paligemma_rerank)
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
        self._completed: list[tuple[int, float, int, str]] = []
        self._run_counter = 0
        self._active_run_id: Any = None
        self._pending_run_id: Any = None
        self._constraints = SVGConstraints()
        self.last_metric_stats: list[dict[str, Any]] = []
        self.last_rerank_stats: list[dict[str, Any]] = []
        self.last_rerank_summary: dict[str, Any] = _empty_rerank_summary()
        self._diffusion_offloaded = False
        self._paligemma_loaded = False
        self._clip_loaded = False
        self._ocr_source = "none"
        self._scorer_search_roots: list[str] = []

    def preload_reranker(self) -> bool:
        """Load the shared PaliGemma singleton before per-item generation timeouts.

        Cold-loading PaliGemma 2 10B can take several minutes. Doing that work
        here keeps it outside ``Model.predict()``'s per-item timer. Unit tests
        that patch ``score_item`` or run without local PaliGemma weights return
        immediately.
        """
        if not self.paligemma_rerank:
            return False
        if self._score_item_overridden():
            return False
        try:
            from picgen.eval.paligemma_loader import load_paligemma, paligemma_is_loaded
        except Exception:
            LOGGER.debug("PaliGemma reranker preload skipped", exc_info=True)
            return False
        if paligemma_is_loaded():
            self._paligemma_loaded = True
            return True
        weights_dir = self._scorer_weights_dir()
        try:
            bundle = load_paligemma(None if weights_dir is None else str(weights_dir))
        except Exception:
            LOGGER.debug("PaliGemma reranker preload skipped", exc_info=True)
            self._paligemma_loaded = False
            return False
        loaded = _paligemma_bundle_loaded(bundle) or paligemma_is_loaded()
        self._paligemma_loaded = bool(loaded)
        return bool(loaded)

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

    def clear_prompt_state(self) -> None:
        """Drop per-prompt completed SVGs so a long predict loop cannot retain them."""
        self._reset_completed()

    def begin_predict_run(self, run_id: Any) -> None:
        """Tag the next generate() so timeout recovery cannot reuse another prompt."""
        self._pending_run_id = run_id

    def best_completed_svg(self, run_id: Any | None = None) -> str | None:
        """Return the highest-scoring legal SVG finished so far, if any."""
        with self._lock:
            if run_id is not None and run_id != self._active_run_id:
                return None
            if not self._completed:
                return None
            _tier, _score, _index, svg = max(self._completed, key=lambda item: (item[0], item[1]))
            return svg

    def generate(self, description: str, questions: list[dict[str, Any]] | None = None) -> str:
        active_questions = self.questions if questions is None else questions
        with self._run_lock:
            if self._pending_run_id is None:
                self._run_counter += 1
                self._active_run_id = self._run_counter
            else:
                self._active_run_id = self._pending_run_id
                self._pending_run_id = None
            self._cancel.clear()
            self._reset_completed()
            self.last_metric_stats = []
            self.last_rerank_stats = []
            self.last_rerank_summary = _empty_rerank_summary()
            self._paligemma_loaded = False
            self._clip_loaded = False
            self._ocr_source = "none"
            self._scorer_search_roots = [
                str(root) for root in candidate_weight_roots(self._scorer_weights_dir())
            ]
            try:
                if self.paligemma_rerank:
                    return self._generate_paligemma_two_stage(
                        description,
                        active_questions,
                        started=time.perf_counter(),
                    )
                best_svg = None
                best_score = -1.0
                best_index = -1
                best_metrics: dict[str, Any] | None = None
                started = time.perf_counter()
                stop_reason = ""
                for index, image in self._iter_candidate_images(description, started=started):
                    try:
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
                            if _candidate_failed(metrics):
                                LOGGER.info(
                                    "skipping failed candidate=%s reason=%s",
                                    index,
                                    metrics.get("fail_reason"),
                                )
                                continue
                            if self._constraints.is_valid(svg):
                                self._record_completed(index, svg, score)
                            if score > best_score:
                                best_score = score
                                best_svg = svg
                                best_index = index
                                best_metrics = metrics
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
                    finally:
                        _close_pil_image(image)
                if best_svg is None:
                    raise RuntimeError("No valid SVG candidate produced")
                LOGGER.info(
                    "selected candidate=%s score=%.4f stop=%s",
                    best_index,
                    best_score,
                    stop_reason or "complete",
                )
                self._record_rerank_summary(
                    selected_index=best_index,
                    selected_perturbed=False,
                    winner_metrics=best_metrics,
                    candidates_total=len(self.last_rerank_stats),
                    candidates_clean=sum(
                        1
                        for item in self.last_rerank_stats
                        if not ocr_metrics_are_dirty(item)
                    ),
                )
                return best_svg
            finally:
                cleanup_cuda_memory(getattr(self.diffusion, "_torch", None))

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

        svg = ensure_valid_svg(self._vectorize(working_image, vectorizer, description=description))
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
            weights_dir=self._scorer_weights_dir(),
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
        weights_dir = self._scorer_weights_dir()
        if weights_dir is not None:
            kwargs["weights_dir"] = str(weights_dir)
        try:
            metrics = score_item(svg, **kwargs)
        except TypeError:
            # Older test doubles may not accept apply_preprocess / weights_dir.
            kwargs.pop("apply_preprocess", None)
            kwargs.pop("weights_dir", None)
            metrics = score_item(svg, **kwargs)
        if isinstance(metrics, dict):
            self._note_ocr_source(metrics.get("ocr_source"))
            if str(metrics.get("aesthetic_source") or "") == "clip" or _clip_bundle_loaded():
                self._clip_loaded = True
        return metrics

    def _score_view(
        self,
        svg: str,
        description: str,
        questions: list[dict[str, Any]] | None,
        item_id: str,
        apply_preprocess: bool,
        rendered_image: Any | None = None,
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
        weights_dir = self._scorer_weights_dir()
        view_kwargs: dict[str, Any] = {
            "description": description,
            "questions": questions,
            "item_id": item_id,
            "weights_dir": weights_dir,
            "apply_preprocess": apply_preprocess,
        }
        if rendered_image is not None:
            view_kwargs["rendered_image"] = rendered_image
        try:
            metrics = score_generation_view(svg, **view_kwargs)
        except TypeError:
            view_kwargs.pop("rendered_image", None)
            metrics = score_generation_view(svg, **view_kwargs)
        if isinstance(metrics, dict):
            self._note_ocr_source(metrics.get("ocr_source"))
            if str(metrics.get("aesthetic_source") or "") == "clip" or _clip_bundle_loaded():
                self._clip_loaded = True
        return metrics

    def _score_svg(
        self,
        svg: str,
        description: str,
        questions: list[dict[str, Any]] | None,
        index: int,
        vectorizer: str,
    ) -> dict[str, Any]:
        item_id = f"cand{index}" if vectorizer == "opencv" else f"cand{index}-{vectorizer}"
        # PaliGemma rerank always inspects both official views so OCR hallucinations
        # cannot hide behind --no-preprocess-aware-rerank.
        if self.paligemma_rerank or self.preprocess_aware_rerank:
            rendered = None
            if not (self._score_item_overridden() or self.paligemma_rerank):
                from picgen.postprocess.metric_opt import _render_svg_image

                rendered = _render_svg_image(svg)
            raw = self._score_view(
                svg,
                description,
                questions,
                item_id,
                apply_preprocess=False,
                rendered_image=rendered,
            )
            preprocessed = self._score_view(
                svg,
                description,
                questions,
                item_id,
                apply_preprocess=True,
                rendered_image=rendered,
            )
            blended = blend_rerank_views(raw, preprocessed)
            if raw.get("fail_reason") or preprocessed.get("fail_reason"):
                blended["fail_reason"] = raw.get("fail_reason") or preprocessed.get("fail_reason")
            return blended
        return self._score_view(svg, description, questions, item_id, apply_preprocess=False)

    def _generate_paligemma_two_stage(
        self,
        description: str,
        questions: list[dict[str, Any]] | None,
        started: float,
    ) -> str:
        """Generate every raster, CLIP-rank, then dual-view PaliGemma rerank."""
        stage1 = self._collect_stage1_candidates(description, questions, started)
        if not stage1:
            raise RuntimeError("No valid SVG candidate produced")
        stage1.sort(key=lambda item: float(item.get("stage1_score") or 0.0), reverse=True)
        self._prepare_paligemma_scoring()
        evaluated: list[dict[str, Any]] = []
        winner: dict[str, Any] | None = None
        try:
            evaluated = self._score_stage2_candidates(stage1, description, questions)
            if evaluated and not any(item.get("ocr_clean") for item in evaluated):
                evaluated.extend(
                    self._perturb_top_stage1_candidate(stage1[0], description, questions)
                )
            if evaluated:
                winner = select_stage2_winner(evaluated, description)
                if not winner.get("ocr_clean"):
                    recovered = self._recover_ocr_clean_candidates(
                        winner,
                        stage1,
                        description,
                        questions,
                    )
                    if recovered:
                        evaluated.extend(recovered)
                        winner = select_stage2_winner(evaluated, description)
        finally:
            self._restore_diffusion_after_scoring()

        if winner is not None and not winner.get("ocr_clean"):
            extra_stage1 = self._collect_ocr_recovery_candidates(
                description,
                questions,
                started,
            )
            if extra_stage1:
                stage1.extend(extra_stage1)
                self._prepare_paligemma_scoring()
                try:
                    extra_evaluated = self._score_stage2_candidates(
                        extra_stage1,
                        description,
                        questions,
                    )
                    evaluated.extend(extra_evaluated)
                    if extra_evaluated:
                        winner = select_stage2_winner(evaluated, description)
                    if winner is not None and not winner.get("ocr_clean"):
                        recovered = self._recover_ocr_clean_candidates(
                            winner,
                            extra_stage1,
                            description,
                            questions,
                        )
                        if recovered:
                            evaluated.extend(recovered)
                            winner = select_stage2_winner(evaluated, description)
                finally:
                    self._restore_diffusion_after_scoring()

        if not evaluated:
            # Fall back to the Stage-1 CLIP winner if Stage 2 produced nothing.
            winner = stage1[0]
            svg = str(winner["svg"])
            score = float(winner.get("stage1_score") or 0.0)
            self._record_completed(int(winner["index"]), svg, score)
            self._record_rerank_summary(
                selected_index=int(winner["index"]),
                selected_perturbed=False,
                winner_metrics=winner.get("stage1_metrics"),
                candidates_total=len(stage1),
                candidates_clean=0,
            )
            self._enforce_required_paligemma()
            return svg

        if winner is None:
            winner = select_stage2_winner(evaluated, description)
        stage2_svg = str(winner.get("svg") or "")
        winner, refinement_tried, refinement_kept, refined_pool = self._refine_stage2_winner(
            winner,
            evaluated,
            description,
            questions,
            started=started,
        )
        pool = list(evaluated)
        for item in refined_pool:
            if all(existing is not item for existing in pool):
                pool.append(item)
        if all(item is not winner for item in pool):
            pool.append(winner)
        winner = select_stage2_winner(pool, description)
        refinement_kept = str(winner.get("svg") or "") != stage2_svg
        self.last_rerank_summary["refinement_kept"] = bool(refinement_kept)
        svg = str(winner["svg"])
        LOGGER.info(
            "selected paligemma candidate=%s score=%.4f ocr_clean=%s perturbed=%s refined=%s",
            winner.get("index"),
            float(winner.get("score") or 0.0),
            bool(winner.get("ocr_clean")),
            bool(winner.get("perturbed")),
            bool(refinement_kept),
        )
        self._record_rerank_summary(
            selected_index=int(winner.get("index") or 0),
            selected_perturbed=bool(winner.get("perturbed")),
            winner_metrics=winner,
            candidates_total=len(evaluated),
            candidates_clean=sum(1 for item in evaluated if item.get("ocr_clean")),
        )
        extra = {
            "stage1_total": len(stage1),
            "stage2_evaluated": len(evaluated),
            "refinement_tried": int(refinement_tried),
            "refinement_kept": bool(refinement_kept),
        }
        self.last_rerank_summary.update(extra)
        summary = getattr(self.last_rerank_stats, "summary", None)
        if isinstance(summary, dict):
            summary.update(extra)
            for key, value in extra.items():
                setattr(self.last_rerank_stats, key, value)
        self._enforce_required_paligemma()
        return svg

    def _collect_stage1_candidates(
        self,
        description: str,
        questions: list[dict[str, Any]] | None,
        started: float,
    ) -> list[dict[str, Any]]:
        collected: list[dict[str, Any]] = []
        for index, image in self._iter_candidate_images(description, started=started):
            if self._cancel.is_set() and collected:
                LOGGER.info("generation cancelled during Stage 1 after candidate=%s", index)
                break
            working_image, guard_report = self._prepare_working_image(index, image)
            for vectorizer in self._active_vectorizers():
                svg = ensure_valid_svg(
                    self._vectorize(working_image, vectorizer, description=description)
                )
                svg = self._maybe_metric_opt_svg(index, svg, working_image, description, vectorizer)
                stage1_metrics = self._stage1_clip_score(svg, description, questions, index, vectorizer)
                if _candidate_failed(stage1_metrics):
                    LOGGER.info(
                        "skipping failed Stage 1 candidate=%s reason=%s",
                        index,
                        stage1_metrics.get("fail_reason"),
                    )
                    continue
                stage1_score = combine_rerank_score(
                    stage1_metrics,
                    aesthetic_weight=self.aesthetic_weight,
                    alignment_weight=self.alignment_weight,
                )
                if self.preprocess_aware_rerank:
                    stage1_score = conservative_view_score(stage1_metrics, stage1_score)
                if guard_report is not None:
                    stage1_score = rerank_priority(stage1_score, guard_report)
                record = {
                    "index": index,
                    "image": working_image,
                    "svg": svg,
                    "vectorizer": vectorizer,
                    "stage1_score": float(stage1_score),
                    "stage1_metrics": stage1_metrics,
                    "guard_report": guard_report,
                    "perturbed": False,
                }
                collected.append(record)
                if self._constraints.is_valid(svg):
                    self._record_completed(index, svg, float(stage1_score))
                LOGGER.info(
                    "stage1 candidate=%s vectorizer=%s clip_score=%.4f bytes=%s",
                    index,
                    vectorizer,
                    stage1_score,
                    stage1_metrics.get("svg_bytes"),
                )
            if self._time_budget_exhausted(started) and collected:
                LOGGER.info(
                    "time budget exhausted during Stage 1 after candidate=%s budget=%.3fs",
                    index,
                    self.time_budget_seconds,
                )
                break
        return collected

    def _collect_ocr_recovery_candidates(
        self,
        description: str,
        questions: list[dict[str, Any]] | None,
        started: float,
    ) -> list[dict[str, Any]]:
        """Generate extra seeded rasters only after every scored candidate stayed dirty."""
        extra = max(0, int(OCR_RECOVERY_EXTRA_CANDIDATES))
        if extra <= 0:
            return []
        LOGGER.info(
            "OCR recovery still dirty; generating %s extra candidate seeds",
            extra,
        )
        collected: list[dict[str, Any]] = []
        for offset, image in self._iter_candidate_images(
            description,
            started=started,
            start_index=self.candidates,
            count=extra,
        ):
            if self._cancel.is_set() and collected:
                LOGGER.info("generation cancelled during OCR recovery after candidate=%s", offset)
                break
            working_image, guard_report = self._prepare_working_image(offset, image)
            for vectorizer in self._active_vectorizers():
                svg = ensure_valid_svg(
                    self._vectorize(working_image, vectorizer, description=description)
                )
                svg = self._maybe_metric_opt_svg(offset, svg, working_image, description, vectorizer)
                stage1_metrics = self._stage1_clip_score(
                    svg, description, questions, offset, vectorizer
                )
                if _candidate_failed(stage1_metrics):
                    LOGGER.info(
                        "skipping failed OCR-recovery candidate=%s reason=%s",
                        offset,
                        stage1_metrics.get("fail_reason"),
                    )
                    continue
                stage1_score = combine_rerank_score(
                    stage1_metrics,
                    aesthetic_weight=self.aesthetic_weight,
                    alignment_weight=self.alignment_weight,
                )
                if self.preprocess_aware_rerank:
                    stage1_score = conservative_view_score(stage1_metrics, stage1_score)
                if guard_report is not None:
                    stage1_score = rerank_priority(stage1_score, guard_report)
                record = {
                    "index": offset,
                    "image": working_image,
                    "svg": svg,
                    "vectorizer": vectorizer,
                    "stage1_score": float(stage1_score),
                    "stage1_metrics": stage1_metrics,
                    "guard_report": guard_report,
                    "perturbed": False,
                }
                collected.append(record)
                if self._constraints.is_valid(svg):
                    self._record_completed(offset, svg, float(stage1_score))
            if self._time_budget_exhausted(started) and collected:
                LOGGER.info(
                    "time budget exhausted during OCR recovery after candidate=%s budget=%.3fs",
                    offset,
                    self.time_budget_seconds,
                )
                break
        collected.sort(key=lambda item: float(item.get("stage1_score") or 0.0), reverse=True)
        return collected

    def _prepare_working_image(self, index: int, image: Any) -> tuple[Any, dict[str, Any] | None]:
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
        return working_image, guard_report

    def _maybe_metric_opt_svg(
        self,
        index: int,
        svg: str,
        image: Any,
        description: str,
        vectorizer: str,
    ) -> str:
        if not self.metric_opt.enabled:
            return svg
        svg_cfg = (
            replace(self.metric_opt, raster_enhance=False)
            if self.metric_opt.raster_enhance
            else self.metric_opt
        )
        optimized = apply_metric_opt(
            svg,
            svg_cfg,
            image=image,
            description=description,
        )
        self.last_metric_stats.append(
            {"candidate": index, "vectorizer": vectorizer, **optimized.stats}
        )
        return optimized.svg

    def _stage1_clip_score(
        self,
        svg: str,
        description: str,
        questions: list[dict[str, Any]] | None,
        index: int,
        vectorizer: str,
    ) -> dict[str, Any]:
        item_id = f"cand{index}" if vectorizer == "opencv" else f"cand{index}-{vectorizer}"
        # Unit tests often patch score_item / score_generation_view. Keep Stage 1
        # off those doubles so Stage 2 remains the PaliGemma ranking pass.
        if self._score_item_overridden():
            return {
                "final": 0.0,
                "aesthetic": 0.0,
                "vqa": 0.0,
                "svg_bytes": len(svg.encode("utf-8")),
                "rerank_backend": "clip_heuristic",
            }
        weights_dir = self._scorer_weights_dir()
        try:
            metrics = score_generation_candidate(
                svg,
                description=description,
                questions=questions,
                item_id=item_id,
                weights_dir=None if weights_dir is None else str(weights_dir),
                preprocess_aware_rerank=self.preprocess_aware_rerank,
            )
            if str(metrics.get("aesthetic_source") or "") == "clip" or _clip_bundle_loaded():
                self._clip_loaded = True
            return metrics
        except Exception:
            LOGGER.debug("Stage 1 CLIP score failed; keeping generation order", exc_info=True)
            return {
                "final": 0.0,
                "svg_bytes": len(svg.encode("utf-8")),
                "rerank_backend": "clip_heuristic",
            }

    def _score_stage2_candidates(
        self,
        stage1: list[dict[str, Any]],
        description: str,
        questions: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        evaluated: list[dict[str, Any]] = []
        # Always score every Stage-1 candidate. Round 6 early-stopped after two
        # OCR-clean dual-view scores >= 0.70 when candidates > 4, which left
        # later rasters unevaluated on official c6.
        for candidate in stage1:
            if self._cancel.is_set() and evaluated:
                break
            scored = self._score_paligemma_candidate(candidate, description, questions)
            if _candidate_failed(scored) or _candidate_failed(scored.get("metrics")):
                LOGGER.info(
                    "skipping failed Stage 2 candidate=%s reason=%s",
                    candidate.get("index"),
                    scored.get("fail_reason") or (scored.get("metrics") or {}).get("fail_reason"),
                )
                continue
            evaluated.append(scored)
        LOGGER.info(
            "stage2 evaluated %s/%s candidates; early_stop=off",
            len(evaluated),
            len(stage1),
        )
        return evaluated

    def _score_paligemma_candidate(
        self,
        candidate: dict[str, Any],
        description: str,
        questions: list[dict[str, Any]] | None,
        *,
        perturbed: bool = False,
    ) -> dict[str, Any]:
        svg = str(candidate["svg"])
        index = int(candidate["index"])
        vectorizer = str(candidate.get("vectorizer") or "opencv")
        item_id = f"cand{index}" if vectorizer == "opencv" else f"cand{index}-{vectorizer}"
        if perturbed:
            item_id = f"{item_id}-perturb"
        raw, preprocessed, skipped_vqa = self._paligemma_dual_view_metrics(
            svg,
            description,
            questions,
            item_id,
        )
        metrics = blend_rerank_views(raw, preprocessed)
        metrics["paligemma_rerank"] = True
        metrics["dual_view"] = True
        ocr_clean = dual_view_ocr_clean(raw, preprocessed)
        score = combine_rerank_score(
            metrics,
            aesthetic_weight=self.aesthetic_weight,
            alignment_weight=self.alignment_weight,
        )
        official_mean = official_mean_final(raw, preprocessed)
        dual_score = dual_view_selection_score(raw, preprocessed)
        if official_mean is not None:
            score = official_mean
        elif dual_score is not None:
            score = dual_score
        else:
            score = conservative_view_score(metrics, score)
        guard_report = candidate.get("guard_report")
        if guard_report is not None:
            score = rerank_priority(score, guard_report)
        ocr_penalty = float(metrics.get("ocr_penalty") or 1.0)
        if self.ocr_penalty_weight is not None and float(self.ocr_penalty_weight) > 0.0:
            score = apply_ocr_rerank_weight(score, ocr_penalty, self.ocr_penalty_weight)
        if not ocr_clean:
            # Keep dirty candidates selectable only when every option is dirty.
            score = float(score) * 0.01
        text_report = self._maybe_text_risk(candidate.get("image"), description, svg)
        if self.text_risk_penalty_strength > 0.0:
            score = apply_text_risk_penalty(
                score,
                float(text_report.get("risk") or 0.0),
                strength=self.text_risk_penalty_strength,
            )
        metrics = dict(metrics)
        metrics["vectorizer"] = vectorizer
        metrics["rerank_score"] = score
        metrics["preprocess_aware_rerank"] = self.preprocess_aware_rerank
        metrics["ocr_clean"] = ocr_clean
        metrics["skipped_vqa"] = skipped_vqa
        metrics["raw_ocr_chars"] = raw.get("ocr_chars")
        metrics["preprocessed_ocr_chars"] = preprocessed.get("ocr_chars")
        metrics["raw_ocr_text"] = raw.get("ocr_text") or raw.get("text") or ""
        metrics["preprocessed_ocr_text"] = preprocessed.get("ocr_text") or preprocessed.get("text") or ""
        metrics["raw_view"] = raw
        metrics["preprocessed_view"] = preprocessed
        self._note_ocr_source(raw.get("ocr_source") or preprocessed.get("ocr_source") or metrics.get("ocr_source"))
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
                "ocr_chars": metrics.get("ocr_chars"),
                "ocr_text": metrics.get("raw_ocr_text") or metrics.get("preprocessed_ocr_text") or metrics.get("ocr_text") or "",
                "ocr_clean": ocr_clean,
                "apply_preprocess": True,
                "svg_bytes": metrics.get("svg_bytes") or len(svg.encode("utf-8")),
                "rerank_backend": metrics.get("rerank_backend") or "paligemma",
                "dual_view": True,
                "perturbed": perturbed,
                "skipped_vqa": skipped_vqa,
                "text_risk": text_report.get("risk"),
                "text_risk_source": text_report.get("source"),
            }
        )
        if self._constraints.is_valid(svg):
            self._record_completed(
                index,
                svg,
                float(score) if ocr_clean else float(score) - 1.0,
                tier=STAGE2_CLEAN_COMPLETED_TIER if ocr_clean else STAGE2_DIRTY_COMPLETED_TIER,
            )
        LOGGER.info(
            "stage2 candidate=%s vectorizer=%s score=%.4f ocr_clean=%s raw_ocr=%s prep_ocr=%s skipped_vqa=%s",
            index,
            vectorizer,
            score,
            ocr_clean,
            raw.get("ocr_chars"),
            preprocessed.get("ocr_chars"),
            skipped_vqa,
        )
        return {
            **candidate,
            "svg": svg,
            "score": float(score),
            "metrics": metrics,
            "ocr_clean": ocr_clean,
            "perturbed": perturbed,
            "raw_view": raw,
            "preprocessed_view": preprocessed,
        }

    def _paligemma_dual_view_metrics(
        self,
        svg: str,
        description: str,
        questions: list[dict[str, Any]] | None,
        item_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any], bool]:
        skipped_vqa = False
        raw_ocr: dict[str, Any] = {}
        prep_ocr: dict[str, Any] = {}
        if not self._score_item_overridden():
            raw_ocr = self._detect_svg_ocr(svg, apply_preprocess=False)
            prep_ocr = self._detect_svg_ocr(svg, apply_preprocess=True)
            if ocr_metrics_are_dirty(raw_ocr) or ocr_metrics_are_dirty(prep_ocr):
                skipped_vqa = True
                raw = self._ocr_only_metrics(svg, raw_ocr, apply_preprocess=False)
                preprocessed = self._ocr_only_metrics(svg, prep_ocr, apply_preprocess=True)
                return raw, preprocessed, skipped_vqa
        raw = self._call_score_item(svg, description, questions, item_id, apply_preprocess=False)
        raw = dict(raw)
        raw.setdefault("apply_preprocess", False)
        raw.setdefault("rerank_backend", "paligemma")
        preprocessed = self._call_score_item(
            svg, description, questions, item_id, apply_preprocess=True
        )
        preprocessed = dict(preprocessed)
        preprocessed.setdefault("apply_preprocess", True)
        preprocessed.setdefault("rerank_backend", "paligemma")
        if not self._score_item_overridden():
            raw.setdefault("ocr_text", raw_ocr.get("text") or raw.get("ocr_text") or "")
            preprocessed.setdefault(
                "ocr_text",
                prep_ocr.get("text") or preprocessed.get("ocr_text") or "",
            )
        return raw, preprocessed, skipped_vqa

    def _ocr_only_metrics(
        self,
        svg: str,
        ocr: dict[str, Any],
        *,
        apply_preprocess: bool,
    ) -> dict[str, Any]:
        chars = int(ocr.get("ocr_chars") or ocr.get("detected_chars") or 0)
        penalty = float(ocr.get("ocr_penalty") if ocr.get("ocr_penalty") is not None else ocr.get("penalty") or 0.0)
        return {
            "final": 0.0,
            "aesthetic": 0.0,
            "vqa": 0.0,
            "vqa_adjusted": 0.0,
            "ocr_penalty": penalty,
            "ocr_chars": chars,
            "ocr_text": ocr.get("text") or ocr.get("ocr_text") or "",
            "probe_failed": bool(ocr.get("probe_failed")),
            "ocr_source": ocr.get("ocr_source") or ocr.get("source") or "none",
            "svg_bytes": len(svg.encode("utf-8")),
            "apply_preprocess": bool(apply_preprocess),
            "rerank_backend": "paligemma",
        }

    def _detect_svg_ocr(self, svg: str, *, apply_preprocess: bool) -> dict[str, Any]:
        from picgen.eval.ocr import detect_text
        from picgen.eval.preprocess import preprocess_image
        from picgen.eval.score import RENDER_SIZE
        from picgen.svg.render import svg_to_png

        weights_dir = self._scorer_weights_dir()
        try:
            image = svg_to_png(svg, width=RENDER_SIZE, height=RENDER_SIZE, validate=False)
            if apply_preprocess:
                image = preprocess_image(image)
            detection = detect_text(
                image,
                weights_dir=None if weights_dir is None else str(weights_dir),
            )
        except Exception:
            LOGGER.debug("dual-view OCR probe failed", exc_info=True)
            # A failed probe must not look OCR-clean; otherwise a watermarked
            # SVG can win rerank and then score ~0 on the official metric.
            return {
                "ocr_chars": 99,
                "ocr_penalty": 0.0,
                "detected_chars": 99,
                "penalty": 0.0,
                "probe_failed": True,
                "text": "",
                "ocr_text": "",
            }
        self._note_ocr_source(detection.get("source"))
        return {
            "ocr_chars": int(detection.get("detected_chars") or 0),
            "ocr_penalty": float(detection.get("penalty") or 0.0),
            "detected_chars": int(detection.get("detected_chars") or 0),
            "penalty": float(detection.get("penalty") or 0.0),
            "ocr_source": detection.get("source"),
            "source": detection.get("source"),
            "text": detection.get("text") or "",
            "ocr_text": detection.get("text") or "",
        }

    def _perturb_top_stage1_candidate(
        self,
        candidate: dict[str, Any],
        description: str,
        questions: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        extras: list[dict[str, Any]] = []
        image = candidate.get("image")
        vectorizer = str(candidate.get("vectorizer") or "opencv")
        original_svg = str(candidate.get("svg") or "")
        if image is None or vectorizer != "opencv":
            return extras
        LOGGER.info("all Stage 2 candidates triggered PaliGemma OCR; trying vectorize perturbations")
        for params in VECTORIZE_OCR_PERTURBATIONS:
            perturb_params = dict(params)
            if classify_category(description) == "abstract":
                perturb_params["compact_masses"] = True
            perturbed_svg = self._vectorize_perturbed(image, perturb_params)
            if not perturbed_svg:
                continue
            perturbed_svg = ensure_valid_svg(perturbed_svg)
            if perturbed_svg == original_svg or not self._constraints.is_valid(perturbed_svg):
                continue
            scored = self._score_paligemma_candidate(
                {**candidate, "svg": perturbed_svg, "perturbed": True},
                description,
                questions,
                perturbed=True,
            )
            extras.append(scored)
            if scored.get("ocr_clean"):
                LOGGER.info("perturbation %s recovered an OCR-clean dual-view candidate", params)
                break
        return extras

    def _recover_ocr_clean_candidates(
        self,
        winner: dict[str, Any],
        stage1: list[dict[str, Any]],
        description: str,
        questions: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        """Retry overlay suppression when the selected SVG is still OCR-dirty."""
        extras: list[dict[str, Any]] = []
        seen_svg = {str(winner.get("svg") or "")}
        ordered: list[dict[str, Any]] = [winner]
        for candidate in stage1:
            if candidate is winner:
                continue
            ordered.append(candidate)
        LOGGER.info("selected candidate is OCR-dirty; retrying overlay suppression")
        for aggressive in (False, True):
            for candidate in ordered:
                image = candidate.get("image")
                vectorizer = str(candidate.get("vectorizer") or "opencv")
                if image is None or vectorizer != "opencv":
                    continue
                try:
                    cleaned = suppress_text_overlays(image, aggressive=aggressive)
                except TypeError:
                    cleaned = suppress_text_overlays(image)
                except Exception:
                    LOGGER.debug("overlay suppression failed", exc_info=True)
                    continue
                suppressed_svg = self._vectorize(
                    cleaned,
                    "opencv",
                    suppress_overlays=False,
                    description=description,
                )
                if not suppressed_svg:
                    continue
                suppressed_svg = ensure_valid_svg(suppressed_svg)
                if suppressed_svg in seen_svg or not self._constraints.is_valid(suppressed_svg):
                    continue
                seen_svg.add(suppressed_svg)
                scored = self._score_paligemma_candidate(
                    {**candidate, "svg": suppressed_svg, "perturbed": True},
                    description,
                    questions,
                    perturbed=True,
                )
                extras.append(scored)
                if scored.get("ocr_clean"):
                    LOGGER.info(
                        "overlay suppression recovered an OCR-clean candidate from index=%s aggressive=%s",
                        candidate.get("index"),
                        aggressive,
                    )
                    return extras
        return extras

    def _svg_within_hard_budget(self, svg: str) -> bool:
        if not svg or not self._constraints.is_valid(svg):
            return False
        return len(svg.encode("utf-8")) <= AESTHETIC_REFINEMENT_MAX_BYTES

    def _refinement_budget_exhausted(self, started: float, refine_started: float) -> bool:
        if self._cancel.is_set():
            return True
        if (time.perf_counter() - refine_started) >= AESTHETIC_REFINEMENT_MAX_SECONDS:
            return True
        return self._time_budget_exhausted(started)

    def _refined_candidate_improves(
        self,
        winner: dict[str, Any],
        refined: dict[str, Any],
    ) -> bool:
        """Keep a richer SVG only when it is OCR-clean, legal, and strictly better."""
        svg = str(refined.get("svg") or "")
        if not refined.get("ocr_clean"):
            return False
        if not self._svg_within_hard_budget(svg):
            return False
        winner_aes = candidate_view_aesthetic(winner)
        refined_aes = candidate_view_aesthetic(refined)
        if refined_aes + AESTHETIC_REFINEMENT_MAX_DROP < winner_aes:
            return False
        return paligemma_selection_key(refined) > paligemma_selection_key(winner)

    def _refine_raster_with_profiles(
        self,
        candidate: dict[str, Any],
        description: str,
        questions: list[dict[str, Any]] | None,
        *,
        started: float,
        refine_started: float,
        profiles: tuple[dict[str, Any], ...],
        seen_svg: set[str],
        remaining: int,
        scored_out: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], int]:
        winner = candidate
        tried = 0
        image = candidate.get("image")
        vectorizer = str(candidate.get("vectorizer") or "opencv")
        if image is None or vectorizer != "opencv" or remaining <= 0:
            return winner, tried
        for params in profiles:
            if tried >= remaining or self._refinement_budget_exhausted(started, refine_started):
                break
            refined_svg = self._vectorize_perturbed(image, params)
            tried += 1
            if not refined_svg:
                continue
            refined_svg = ensure_valid_svg(refined_svg)
            if refined_svg in seen_svg or not self._svg_within_hard_budget(refined_svg):
                continue
            seen_svg.add(refined_svg)
            scored = self._score_paligemma_candidate(
                {**candidate, "svg": refined_svg, "perturbed": True},
                description,
                questions,
                perturbed=True,
            )
            if scored_out is not None and self._refined_candidate_improves(candidate, scored):
                scored_out.append(scored)
            LOGGER.info(
                "aesthetic refine candidate=%s params=%s score=%.4f ocr_clean=%s bytes=%s",
                candidate.get("index"),
                params,
                float(scored.get("score") or 0.0),
                bool(scored.get("ocr_clean")),
                len(refined_svg.encode("utf-8")),
            )
            if self._refined_candidate_improves(winner, scored):
                winner = scored
                LOGGER.info(
                    "kept aesthetic refinement for candidate=%s score=%.4f",
                    winner.get("index"),
                    float(winner.get("score") or 0.0),
                )
        return winner, tried

    def _refine_stage2_winner(
        self,
        winner: dict[str, Any],
        evaluated: list[dict[str, Any]],
        description: str,
        questions: list[dict[str, Any]] | None,
        *,
        started: float,
    ) -> tuple[dict[str, Any], int, bool, list[dict[str, Any]]]:
        """Re-vectorize the Stage-2 winner with richer profiles and keep monotonic gains.

        ``paligemma_selection_key`` ranks OCR-clean dual-view candidates by the
        official OFF/ON mean final, then the weaker view, then aesthetic. A
        refinement that lifts aesthetic but drops VQA therefore loses on the
        mean final and is discarded. A refinement that lifts VQA but drops
        aesthetic is also discarded, which blocks the Round 9 b679e3 collapse.
        Abstract winners use compact-mass profiles instead of dense 8–10 color
        traces.

        Round 10 let the unrefined winner consume every refinement slot. When
        an extra candidate won by a narrow Stage-2 margin, the close runner-up
        never received the compact profiles that had lifted the same raster in
        a smaller pool. Runner-up refinement now has a reserved profile budget
        so a better-refinable neighbor can still overtake after tracing.
        """
        original_svg = str(winner.get("svg") or "")
        refine_started = time.perf_counter()
        seen_svg = {original_svg}
        abstract = classify_category(description) == "abstract"
        profile_source = VECTORIZE_ABSTRACT_PROFILES if abstract else VECTORIZE_AESTHETIC_PROFILES
        profiles = profile_source[:AESTHETIC_REFINEMENT_MAX_PROFILES]
        refined_pool: list[dict[str, Any]] = []
        refined, tried = self._refine_raster_with_profiles(
            winner,
            description,
            questions,
            started=started,
            refine_started=refine_started,
            profiles=profiles,
            seen_svg=seen_svg,
            remaining=AESTHETIC_REFINEMENT_MAX_PROFILES,
            scored_out=refined_pool,
        )
        kept = str(refined.get("svg") or "") != original_svg
        runner_up = self._close_refinement_runner_up(winner, evaluated, original_svg)
        if runner_up is not None and not self._refinement_budget_exhausted(started, refine_started):
            runner_refined, runner_tried = self._refine_raster_with_profiles(
                runner_up,
                description,
                questions,
                started=started,
                refine_started=refine_started,
                profiles=profiles[:AESTHETIC_REFINEMENT_RUNNER_UP_PROFILES],
                seen_svg=seen_svg,
                remaining=AESTHETIC_REFINEMENT_RUNNER_UP_PROFILES,
                scored_out=refined_pool,
            )
            tried += runner_tried
            if self._refined_candidate_improves(refined, runner_refined):
                refined = runner_refined
                kept = True
        self.last_rerank_summary["refinement_tried"] = int(tried)
        self.last_rerank_summary["refinement_kept"] = bool(kept)
        return refined, tried, kept, refined_pool

    def _close_refinement_runner_up(
        self,
        winner: dict[str, Any],
        evaluated: list[dict[str, Any]],
        original_svg: str,
    ) -> dict[str, Any] | None:
        ranked = sorted(evaluated, key=paligemma_selection_key, reverse=True)
        runner_up = next(
            (
                item
                for item in ranked
                if str(item.get("svg") or "") != original_svg
                and item.get("image") is not None
            ),
            None,
        )
        if runner_up is None:
            return None
        winner_mean = official_mean_final(
            winner.get("raw_view"),
            winner.get("preprocessed_view"),
        )
        runner_mean = official_mean_final(
            runner_up.get("raw_view"),
            runner_up.get("preprocessed_view"),
        )
        close = (
            winner_mean is not None
            and runner_mean is not None
            and abs(float(winner_mean) - float(runner_mean))
            <= AESTHETIC_REFINEMENT_RUNNER_UP_MARGIN
        )
        if close:
            return runner_up
        return None

    def _vectorize_perturbed(self, image: Any, params: dict[str, Any]) -> str | None:
        converter = image_to_svg
        accepted: dict[str, Any] = {}
        try:
            signature = inspect.signature(converter)
            var_keyword = any(
                param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()
            )
            for key, value in params.items():
                if var_keyword or key in signature.parameters:
                    accepted[key] = value
        except (TypeError, ValueError):
            accepted = dict(params)
        try:
            if accepted:
                return converter(image, **accepted)
            return converter(image)
        except TypeError:
            if "n_colors" in params:
                try:
                    return converter(image, n_colors=params["n_colors"])
                except TypeError:
                    pass
            try:
                return converter(image)
            except Exception:
                LOGGER.debug("perturbed vectorize failed", exc_info=True)
                return None
        except Exception:
            LOGGER.debug("perturbed vectorize failed", exc_info=True)
            return None

    def _prepare_paligemma_scoring(self) -> None:
        """Free diffusion VRAM, then reuse the process-wide PaliGemma singleton."""
        self._empty_accelerator_cache()
        self._offload_diffusion_to_cpu()
        weights_dir = self._scorer_weights_dir()
        self._scorer_search_roots = [
            str(root) for root in candidate_weight_roots(weights_dir)
        ]
        bundle = None
        try:
            from picgen.eval.paligemma_loader import load_paligemma, paligemma_is_loaded

            bundle = load_paligemma(None if weights_dir is None else str(weights_dir))
            self._paligemma_loaded = _paligemma_bundle_loaded(bundle) or paligemma_is_loaded()
        except Exception:
            LOGGER.debug("PaliGemma singleton preload skipped", exc_info=True)
            self._paligemma_loaded = False
        if self.paligemma_rerank and not self._paligemma_loaded:
            LOGGER.warning(
                "PaliGemma rerank is enabled but PaliGemma 2 10B did not load; "
                "OCR will fall back to the heuristic detector. searched_roots=%s",
                self._scorer_search_roots,
            )
            if self.require_paligemma_rerank:
                raise RuntimeError(
                    "PaliGemma 2 10B failed to load while require_paligemma_rerank=True; "
                    f"searched roots: {self._scorer_search_roots}"
                )
        self._empty_accelerator_cache()

    def _restore_diffusion_after_scoring(self) -> None:
        self._restore_diffusion_device()
        self._empty_accelerator_cache()

    def _offload_diffusion_to_cpu(self) -> None:
        pipe = getattr(self.diffusion, "_pipe", None)
        if pipe is None:
            return
        to_method = getattr(pipe, "to", None)
        if not callable(to_method):
            return
        try:
            import torch

            if not torch.cuda.is_available():
                return
        except Exception:
            return
        try:
            to_method("cpu")
            self._diffusion_offloaded = True
            LOGGER.info("moved diffusion pipeline to CPU before PaliGemma scoring")
        except Exception:
            LOGGER.debug("failed to move diffusion pipeline to CPU", exc_info=True)
            releaser = getattr(self.diffusion, "unload", None) or getattr(self.diffusion, "release", None)
            if callable(releaser):
                try:
                    releaser()
                    self._diffusion_offloaded = False
                except Exception:
                    LOGGER.debug("failed to unload diffusion pipeline", exc_info=True)
        self._empty_accelerator_cache()

    def _restore_diffusion_device(self) -> None:
        if not self._diffusion_offloaded:
            return
        pipe = getattr(self.diffusion, "_pipe", None)
        device = getattr(self.diffusion, "device", None)
        self._diffusion_offloaded = False
        if pipe is None or not device:
            return
        to_method = getattr(pipe, "to", None)
        if not callable(to_method):
            return
        try:
            to_method(device)
            LOGGER.info("restored diffusion pipeline to %s after PaliGemma scoring", device)
        except Exception:
            LOGGER.debug("failed to restore diffusion pipeline; next generate() will reload", exc_info=True)
            releaser = getattr(self.diffusion, "unload", None) or getattr(self.diffusion, "release", None)
            if callable(releaser):
                try:
                    releaser()
                except Exception:
                    LOGGER.debug("failed to unload diffusion pipeline after restore error", exc_info=True)

    def _empty_accelerator_cache(self) -> None:
        gc.collect()
        try:
            import torch
        except ImportError:
            return
        cuda = getattr(torch, "cuda", None)
        if cuda is None:
            return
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

    def _scorer_weights_dir(self) -> str | None:
        return resolve_scorer_weights_dir(self.diffusion)

    def _note_ocr_source(self, source: Any) -> None:
        normalized = _normalize_ocr_source(source)
        if normalized == "paligemma":
            self._ocr_source = "paligemma"
        elif normalized == "heuristic" and self._ocr_source != "paligemma":
            self._ocr_source = "heuristic"

    def _enforce_required_paligemma(self) -> None:
        if not self.paligemma_rerank:
            return
        if self._ocr_source != "paligemma":
            LOGGER.warning(
                "PaliGemma rerank fell back to %s OCR; searched_roots=%s",
                self._ocr_source,
                self._scorer_search_roots,
            )
        if not self.require_paligemma_rerank:
            return
        if self._paligemma_loaded and self._ocr_source == "paligemma":
            return
        raise RuntimeError(
            "PaliGemma rerank requires real PaliGemma OCR "
            f"(loaded={self._paligemma_loaded}, ocr_source={self._ocr_source}); "
            f"searched roots: {self._scorer_search_roots}"
        )

    def _record_rerank_summary(
        self,
        *,
        selected_index: int,
        selected_perturbed: bool,
        winner_metrics: dict[str, Any] | None,
        candidates_total: int,
        candidates_clean: int,
    ) -> None:
        payload = winner_metrics or {}
        metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else payload
        raw = payload.get("raw_view") or metrics.get("raw_view") or {}
        preprocessed = payload.get("preprocessed_view") or metrics.get("preprocessed_view") or {}
        raw_chars = raw.get("ocr_chars")
        if raw_chars is None:
            raw_chars = metrics.get("raw_ocr_chars", metrics.get("ocr_chars") or 0)
        pre_chars = preprocessed.get("ocr_chars")
        if pre_chars is None:
            pre_chars = metrics.get("preprocessed_ocr_chars", metrics.get("ocr_chars") or 0)
        final_off = raw.get("final")
        final_on = preprocessed.get("final")
        if self._clip_loaded is False:
            self._clip_loaded = _clip_bundle_loaded()
        summary = {
            "paligemma_rerank_enabled": bool(self.paligemma_rerank),
            "paligemma_loaded": bool(self._paligemma_loaded),
            "clip_loaded": bool(self._clip_loaded),
            "ocr_source": self._ocr_source if self.paligemma_rerank else (
                self._ocr_source if self._ocr_source != "none" else "heuristic"
            ),
            "selected_candidate_index": int(selected_index),
            "selected_perturbed": bool(selected_perturbed),
            "candidates_total": int(candidates_total),
            "candidates_clean": int(candidates_clean),
            "selected_ocr_raw_chars": int(raw_chars or 0),
            "selected_ocr_pre_chars": int(pre_chars or 0),
            "selected_final_off": None if final_off is None else float(final_off),
            "selected_final_on": None if final_on is None else float(final_on),
            "refinement_tried": int(self.last_rerank_summary.get("refinement_tried") or 0),
            "refinement_kept": bool(self.last_rerank_summary.get("refinement_kept")),
        }
        self.last_rerank_summary = summary
        # Keep last_rerank_stats as the per-candidate list used by existing tests,
        # and also expose the generate()-level summary fields on that object.
        rows = list(self.last_rerank_stats)
        stats = _RerankStats(rows, summary)
        self.last_rerank_stats = stats

    def _vectorize(
        self,
        image: Any,
        vectorizer: str,
        *,
        suppress_overlays: bool = False,
        description: str = "",
    ) -> str:
        if vectorizer == "vtracer":
            return image_to_svg_vtracer(image)
        compact = classify_category(description) == "abstract"
        kwargs: dict[str, Any] = {}
        if suppress_overlays:
            kwargs["suppress_overlays"] = True
        if compact:
            kwargs["compact_masses"] = True
        if not kwargs:
            return image_to_svg(image)
        try:
            return image_to_svg(image, **kwargs)
        except TypeError:
            if suppress_overlays:
                return image_to_svg(image, suppress_overlays=True)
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

    def _iter_candidate_images(
        self,
        description: str,
        started: float | None = None,
        start_index: int = 0,
        count: int | None = None,
    ):
        """Yield rasters one candidate at a time so timeouts can keep finished SVGs."""
        diffusion = self.diffusion
        total = self.candidates if count is None else max(0, int(count))
        first = max(0, int(start_index))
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
            for offset in range(total):
                index = first + offset
                if self._cancel.is_set() and (offset > 0 or first > 0):
                    break
                if (offset > 0 or first > 0) and started is not None and self._time_budget_exhausted(started):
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

    def _record_completed(
        self,
        index: int,
        svg: str,
        score: float,
        tier: int = STAGE1_COMPLETED_TIER,
    ) -> None:
        with self._lock:
            self._completed.append((int(tier), float(score), int(index), svg))
