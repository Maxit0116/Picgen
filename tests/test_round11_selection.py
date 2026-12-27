"""Round 11 runner-up refinement, abstract near-ties, and VQA-collapse guards."""

from __future__ import annotations

from PIL import Image

from picgen.generate.pipeline import (
    ABSTRACT_NEAR_TIE_FINAL,
    AESTHETIC_REFINEMENT_MAX_PROFILES,
    AESTHETIC_REFINEMENT_RUNNER_UP_PROFILES,
    STAGE1_COMPLETED_TIER,
    STAGE2_CLEAN_COMPLETED_TIER,
    VQA_COLLAPSE_CEILING,
    DiffusionSvgBackend,
    recover_abstract_near_tie_winner,
    recover_vqa_collapse_winner,
    select_stage2_winner,
)


PRETTY_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#6b2a32"/>'
    '<polygon points="70,80 150,60 190,140 110,170" fill="#2bb7b3"/>'
    '<polygon points="210,90 310,110 280,200 190,170" fill="#2bb7b3"/>'
    "</svg>"
)
REFINED_PRETTY_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#6e2430"/>'
    '<polygon points="64,72 156,52 198,142 108,176" fill="#27c0bb"/>'
    '<polygon points="206,84 318,108 286,208 188,172" fill="#27c0bb"/>'
    '<circle cx="192" cy="250" r="36" fill="#2bb7b3"/>'
    "</svg>"
)
LATTICE_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#1f7a3a"/>'
    '<rect x="40" y="40" width="300" height="28" fill="#b42318"/>'
    '<rect x="40" y="120" width="300" height="28" fill="#d97706"/>'
    '<rect x="40" y="200" width="300" height="28" fill="#b42318"/>'
    "</svg>"
)
ALIGNED_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#d4b483"/>'
    '<rect x="0" y="0" width="384" height="140" fill="#3ec6d8"/>'
    "</svg>"
)
COLLAPSED_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="384" viewBox="0 0 384 384">'
    '<rect x="0" y="0" width="384" height="384" fill="#2244aa"/>'
    '<circle cx="192" cy="192" r="80" fill="#88aa44"/>'
    "</svg>"
)
STAGE2_SVG = ALIGNED_SVG
CLIP_SVG = COLLAPSED_SVG


class TwoShadeDiffusion:
    def __init__(self, weights_dir=None, seed=42, candidates=1, **_kwargs):
        self.weights_dir = weights_dir
        self.weights_root = weights_dir
        self.seed = seed
        self.candidates = candidates

    def generate_candidates(self, description: str):
        shade = 80 if int(self.seed) % 2 == 0 else 200
        return [Image.new("RGB", (32, 32), (shade, shade, shade))]


def _install(monkeypatch, fake):
    monkeypatch.setattr("picgen.generate.pipeline.DiffusionBackend", lambda **kwargs: fake)
    return fake


def _item(
    svg: str,
    final: float,
    aesthetic: float,
    *,
    vqa: float | None = None,
    ocr_clean: bool = True,
) -> dict:
    alignment = final if vqa is None else vqa
    view = {
        "final": final,
        "aesthetic": aesthetic,
        "vqa": alignment,
        "vqa_adjusted": alignment,
        "ocr_penalty": 1.0,
    }
    return {
        "svg": svg,
        "ocr_clean": ocr_clean,
        "score": final,
        "raw_view": dict(view),
        "preprocessed_view": dict(view),
        "metrics": {"aesthetic": aesthetic, "final": final, "vqa": alignment, "vqa_adjusted": alignment},
        "stage1_score": final,
        "image": Image.new("RGB", (8, 8), (120, 80, 80)),
    }


def test_round11_refinement_budget_covers_close_runner_up():
    assert AESTHETIC_REFINEMENT_RUNNER_UP_PROFILES >= 2
    assert AESTHETIC_REFINEMENT_MAX_PROFILES >= 4
    assert ABSTRACT_NEAR_TIE_FINAL <= 0.006
    assert VQA_COLLAPSE_CEILING <= 0.30


def test_abstract_near_tie_keeps_prettier_candidate():
    winner = _item(LATTICE_SVG, final=0.6673, aesthetic=0.468)
    prettier = _item(PRETTY_SVG, final=0.6659, aesthetic=0.479)
    chosen = recover_abstract_near_tie_winner(
        [winner, prettier],
        winner,
        "a maroon dodecahedron interwoven with teal threads",
    )
    assert chosen["svg"] == PRETTY_SVG


def test_abstract_near_tie_keeps_clear_final_winner():
    winner = _item(LATTICE_SVG, final=0.6900, aesthetic=0.468)
    prettier = _item(PRETTY_SVG, final=0.6659, aesthetic=0.492)
    chosen = recover_abstract_near_tie_winner(
        [winner, prettier],
        winner,
        "a maroon dodecahedron interwoven with teal threads",
    )
    assert chosen["svg"] == LATTICE_SVG


def test_fashion_near_tie_stays_final_first():
    winner = _item(LATTICE_SVG, final=0.6673, aesthetic=0.468)
    prettier = _item(PRETTY_SVG, final=0.6659, aesthetic=0.492)
    chosen = recover_abstract_near_tie_winner(
        [winner, prettier],
        winner,
        "a purple silk scarf with tassel trim",
    )
    assert chosen["svg"] == LATTICE_SVG


def test_vqa_collapse_recovers_aligned_ocr_clean_candidate():
    collapsed = _item(COLLAPSED_SVG, final=0.1108, aesthetic=0.453, vqa=0.093)
    aligned = _item(ALIGNED_SVG, final=0.6381, aesthetic=0.444, vqa=0.716)
    chosen = recover_vqa_collapse_winner([collapsed, aligned], collapsed)
    assert chosen["svg"] == ALIGNED_SVG
    kept = select_stage2_winner(
        [collapsed, aligned],
        "golden sand dunes under a turquoise noon sky",
    )
    assert kept["svg"] == ALIGNED_SVG


def test_vqa_recovery_keeps_healthy_winner():
    winner = _item(ALIGNED_SVG, final=0.72, aesthetic=0.48, vqa=0.80)
    other = _item(COLLAPSED_SVG, final=0.70, aesthetic=0.50, vqa=0.77)
    chosen = recover_vqa_collapse_winner([winner, other], winner)
    assert chosen["svg"] == ALIGNED_SVG


def test_timeout_best_completed_prefers_stage2_over_clip_score(monkeypatch):
    fake = TwoShadeDiffusion(candidates=2, seed=42)
    _install(monkeypatch, fake)
    backend = DiffusionSvgBackend(candidates=2, paligemma_rerank=True)
    backend._reset_completed()
    backend._record_completed(6, CLIP_SVG, 0.91, tier=STAGE1_COMPLETED_TIER)
    backend._record_completed(4, STAGE2_SVG, 0.64, tier=STAGE2_CLEAN_COMPLETED_TIER)
    assert backend.best_completed_svg() == STAGE2_SVG


def test_close_runner_up_refinement_overtakes_narrow_extra_candidate(monkeypatch):
    fake = TwoShadeDiffusion(candidates=2, seed=42)
    _install(monkeypatch, fake)

    def fake_vectorize(image, n_colors=None, epsilon_ratio=None, compact_masses=False, **_kwargs):
        shade = image.getpixel((0, 0))[0]
        refining = n_colors is not None or epsilon_ratio is not None
        if shade >= 160:
            return LATTICE_SVG
        if refining:
            return REFINED_PRETTY_SVG
        return PRETTY_SVG

    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", fake_vectorize)

    def fake_score(svg_code: str, **kwargs):
        table = {
            PRETTY_SVG: (0.665919, 0.470, 0.750),
            REFINED_PRETTY_SVG: (0.673759, 0.499, 0.751),
            LATTICE_SVG: (0.667272, 0.474, 0.748),
        }
        final, aesthetic, vqa = table.get(svg_code, (0.50, 0.40, 0.50))
        return {
            "final": final,
            "aesthetic": aesthetic,
            "vqa": vqa,
            "vqa_adjusted": vqa,
            "ocr_penalty": 1.0,
            "ocr_chars": 0,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "apply_preprocess": bool(kwargs.get("apply_preprocess")),
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)
    backend = DiffusionSvgBackend(
        candidates=2,
        seed=42,
        paligemma_rerank=True,
        preprocess_aware_rerank=True,
    )
    svg = backend.generate("a maroon dodecahedron interwoven with teal threads")
    assert svg == REFINED_PRETTY_SVG
    assert backend.last_rerank_summary["refinement_kept"] is True
    assert backend.last_rerank_summary["refinement_tried"] > AESTHETIC_REFINEMENT_MAX_PROFILES
    assert len(svg.encode("utf-8")) <= 10000


def test_clear_fashion_winner_is_not_displaced_by_runner_up_refine(monkeypatch):
    fake = TwoShadeDiffusion(candidates=2, seed=42)
    _install(monkeypatch, fake)

    def fake_vectorize(image, n_colors=None, epsilon_ratio=None, **_kwargs):
        shade = image.getpixel((0, 0))[0]
        refining = n_colors is not None or epsilon_ratio is not None
        if shade >= 160:
            return LATTICE_SVG
        if refining:
            return REFINED_PRETTY_SVG
        return PRETTY_SVG

    monkeypatch.setattr("picgen.generate.pipeline.image_to_svg", fake_vectorize)

    def fake_score(svg_code: str, **kwargs):
        table = {
            PRETTY_SVG: (0.640, 0.50, 0.70),
            REFINED_PRETTY_SVG: (0.655, 0.52, 0.71),
            LATTICE_SVG: (0.720, 0.47, 0.80),
        }
        final, aesthetic, vqa = table.get(svg_code, (0.50, 0.40, 0.50))
        return {
            "final": final,
            "aesthetic": aesthetic,
            "vqa": vqa,
            "vqa_adjusted": vqa,
            "ocr_penalty": 1.0,
            "ocr_chars": 0,
            "svg_bytes": len(svg_code.encode("utf-8")),
            "apply_preprocess": bool(kwargs.get("apply_preprocess")),
        }

    monkeypatch.setattr("picgen.generate.pipeline.score_item", fake_score)
    backend = DiffusionSvgBackend(
        candidates=2,
        seed=42,
        paligemma_rerank=True,
        preprocess_aware_rerank=True,
    )
    svg = backend.generate("black and white checkered pants")
    assert svg == LATTICE_SVG
