"""VQA scoring from local questions, with a color/shape proxy when PaliGemma is absent."""

from __future__ import annotations

import ast
import csv
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from picgen.eval.ocr import missing_ocr_models
from picgen.eval.paligemma_loader import PALIGEMMA_CACHE as _VQA_CACHE
from picgen.eval.paligemma_loader import load_paligemma, prepare_model_inputs, release_paligemma, unload_paligemma

LOGGER = logging.getLogger("picgen.eval.vqa")

COLOR_RGB = {
    "red": (214, 69, 69),
    "orange": (224, 122, 61),
    "yellow": (226, 192, 68),
    "green": (63, 143, 90),
    "blue": (61, 111, 182),
    "purple": (122, 78, 163),
    "pink": (217, 120, 160),
    "black": (34, 34, 34),
    "white": (247, 244, 238),
    "gray": (138, 143, 152),
    "grey": (138, 143, 152),
    "brown": (138, 90, 59),
    "gold": (198, 161, 91),
    "silver": (192, 197, 206),
    "navy": (36, 54, 86),
    "teal": (47, 127, 122),
    "maroon": (122, 46, 58),
    "crimson": (180, 35, 58),
    "azure": (61, 143, 209),
    "khaki": (183, 163, 106),
    "magenta": (196, 61, 141),
    "burgundy": (124, 45, 58),
    "bronze": (176, 141, 87),
    "cyan": (64, 196, 196),
}

SHAPE_WORDS = {
    "circle": "circle",
    "circles": "circle",
    "round": "circle",
    "rectangle": "rectangle",
    "rectangles": "rectangle",
    "square": "rectangle",
    "squares": "rectangle",
    "triangle": "triangle",
    "triangles": "triangle",
    "pyramid": "triangle",
    "pyramids": "triangle",
    "polygon": "polygon",
    "crescent": "crescent",
    "crescents": "crescent",
    "grid": "grid",
    "cone": "triangle",
}

YES_WORDS = {"yes", "true", "y"}
NO_WORDS = {"no", "false", "n"}


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _as_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, np.ndarray):
        array = image
        if array.ndim == 2:
            array = np.stack([array, array, array], axis=-1)
        return array[..., :3].astype(np.uint8)
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _maybe_parse(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return value
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text[0] in "[{":
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            try:
                return ast.literal_eval(text)
            except (ValueError, SyntaxError):
                return text
    return text


def _normalize_question(raw: dict[str, Any], fallback_id: str | None = None) -> dict[str, Any] | None:
    question = raw.get("question") or raw.get("prompt") or raw.get("query")
    if not question:
        return None
    choices = _maybe_parse(raw.get("choices") or raw.get("options"))
    if isinstance(choices, str):
        choices = [part.strip() for part in re.split(r"[|;]", choices) if part.strip()]
    if not isinstance(choices, list) or not choices:
        choices = ["yes", "no"]
    choices = [str(choice) for choice in choices]
    answer = raw.get("answer") or raw.get("label") or raw.get("correct")
    if answer is None:
        answer = choices[0]
    answer = str(_maybe_parse(answer) if not isinstance(answer, str) else answer)
    item_id = str(raw.get("id") or raw.get("item_id") or fallback_id or "")
    return {
        "id": item_id,
        "question": str(question),
        "choices": choices,
        "answer": answer,
    }


def _questions_from_row(row: dict[str, Any]) -> list[dict[str, Any]]:
    item_id = str(row.get("id") or "")
    questions = _maybe_parse(row.get("question") or row.get("questions"))
    choices = _maybe_parse(row.get("choices"))
    answers = _maybe_parse(row.get("answer") or row.get("answers"))

    if isinstance(questions, list):
        items: list[dict[str, Any]] = []
        choice_list = choices if isinstance(choices, list) else [None] * len(questions)
        answer_list = answers if isinstance(answers, list) else [answers] * len(questions)
        for index, question in enumerate(questions):
            raw = {
                "id": item_id,
                "question": question,
                "choices": choice_list[index] if index < len(choice_list) else None,
                "answer": answer_list[index] if index < len(answer_list) else None,
            }
            normalized = _normalize_question(raw, fallback_id=item_id)
            if normalized:
                items.append(normalized)
        return items

    normalized = _normalize_question(row, fallback_id=item_id)
    return [normalized] if normalized else []


def load_questions(path: str | Path | None) -> dict[str, list[dict[str, Any]]]:
    """Load questions from CSV, JSON, or parquet. Missing files return {}."""
    if path is None:
        return {}
    file_path = Path(path)
    if not file_path.exists():
        return {}

    grouped: dict[str, list[dict[str, Any]]] = {}

    def _add(item: dict[str, Any]) -> None:
        item_id = item.get("id") or ""
        grouped.setdefault(str(item_id), []).append(item)

    suffix = file_path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "questions" in payload:
            payload = payload["questions"]
        if isinstance(payload, dict):
            for item_id, value in payload.items():
                rows = value if isinstance(value, list) else [value]
                for row in rows:
                    if isinstance(row, str):
                        row = {"question": row, "id": item_id}
                    elif isinstance(row, dict):
                        row = {**row, "id": row.get("id") or item_id}
                    else:
                        continue
                    for item in _questions_from_row(row):
                        _add(item)
        elif isinstance(payload, list):
            for row in payload:
                if isinstance(row, dict):
                    for item in _questions_from_row(row):
                        _add(item)
        return grouped

    if suffix in {".parquet", ".pq"}:
        try:
            import pandas as pd
        except ImportError:
            return {}
        frame = pd.read_parquet(file_path)
        for row in frame.to_dict(orient="records"):
            for item in _questions_from_row(row):
                _add(item)
        return grouped

    with file_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            for item in _questions_from_row(row):
                _add(item)
    return grouped


def questions_from_description(description: str, item_id: str = "") -> list[dict[str, Any]]:
    text = (description or "").strip().lower()
    questions: list[dict[str, Any]] = []
    for color in COLOR_RGB:
        if re.search(rf"\b{re.escape(color)}\b", text):
            questions.append(
                {
                    "id": item_id,
                    "question": f"Does the image contain {color}?",
                    "choices": ["yes", "no"],
                    "answer": "yes",
                }
            )
    for word, shape in SHAPE_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", text):
            questions.append(
                {
                    "id": item_id,
                    "question": f"Is there a {shape} in the image?",
                    "choices": ["yes", "no"],
                    "answer": "yes",
                }
            )
    if not questions:
        questions.append(
            {
                "id": item_id,
                "question": f"Does the image match the description: {description}?",
                "choices": ["yes", "no"],
                "answer": "yes",
            }
        )
    # Keep a small, stable set similar to the official 4-question format.
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in questions:
        key = item["question"]
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
        if len(unique) >= 4:
            break
    return unique


def _color_presence(rgb: np.ndarray, color_name: str) -> float:
    target = np.array(COLOR_RGB[color_name], dtype=np.float32)
    pixels = rgb.astype(np.float32)
    distance = np.linalg.norm(pixels - target, axis=-1)
    close = distance < 78.0
    fraction = float(close.mean())
    # Also reward a dominant quantized color near the target.
    return _clip01(fraction / 0.08)


def _region_slice(rgb: np.ndarray, question: str) -> np.ndarray:
    height = rgb.shape[0]
    lowered = question.lower()
    if any(word in lowered for word in ("sky", "above", "top", "cloud")):
        return rgb[: max(1, height // 2)]
    if any(word in lowered for word in ("ground", "bottom", "below", "plain", "snow")):
        return rgb[height // 2 :]
    return rgb


def _shape_presence(rgb: np.ndarray, shape: str) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 120)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.15

    hits = 0
    considered = 0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 40:
            continue
        considered += 1
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.04 * peri, True)
        vertices = len(approx)
        circularity = 0.0 if peri == 0 else float(4.0 * np.pi * area / (peri * peri))
        if shape == "circle" and circularity > 0.7:
            hits += 1
        elif shape == "rectangle" and vertices == 4:
            hits += 1
        elif shape == "triangle" and vertices == 3:
            hits += 1
        elif shape == "polygon" and vertices >= 5:
            hits += 1
        elif shape == "crescent" and 0.35 < circularity < 0.75 and vertices >= 5:
            hits += 1
        elif shape == "grid":
            hits += 1 if vertices == 4 else 0
    if considered == 0:
        return 0.15
    if shape == "grid":
        return _clip01(hits / 6.0)
    return _clip01(hits / max(considered, 1) + (0.35 if hits else 0.0))


def cue_match_score(text: str, image: Image.Image | np.ndarray) -> float:
    rgb = _as_rgb_array(image)
    region = _region_slice(rgb, text)
    lowered = (text or "").lower()
    scores: list[float] = []
    for color in COLOR_RGB:
        if re.search(rf"\b{re.escape(color)}\b", lowered):
            scores.append(_color_presence(region, color))
    for word, shape in SHAPE_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", lowered):
            scores.append(_shape_presence(region, shape))
    if "night" in lowered or "dusk" in lowered or "starlit" in lowered:
        luminance = float(region.mean())
        scores.append(_clip01(1.0 - luminance / 180.0))
    if "snow" in lowered or "white" in lowered:
        scores.append(_color_presence(region, "white"))
    if not scores:
        # Weak fallback: non-empty, non-flat images get partial credit.
        contrast = float(region.astype(np.float32).std())
        return round(_clip01(0.35 + min(contrast / 120.0, 0.4)), 6)
    return round(_clip01(float(sum(scores) / len(scores))), 6)


def _softmax(values: list[float], temperature: float = 0.35) -> list[float]:
    array = np.asarray(values, dtype=np.float64) / max(temperature, 1e-6)
    array = array - array.max()
    exp = np.exp(array)
    total = float(exp.sum())
    if total <= 0:
        return [1.0 / max(len(values), 1)] * len(values)
    return [float(item / total) for item in exp]


def proxy_question_score(image: Image.Image | np.ndarray, item: dict[str, Any]) -> float:
    question = str(item.get("question") or "")
    choices = [str(choice) for choice in (item.get("choices") or ["yes", "no"])]
    answer = str(item.get("answer") or choices[0])
    lowered_choices = [choice.lower() for choice in choices]

    raw_scores: list[float] = []
    for choice in choices:
        choice_l = choice.lower()
        if choice_l in YES_WORDS:
            raw_scores.append(cue_match_score(question, image))
        elif choice_l in NO_WORDS:
            raw_scores.append(1.0 - cue_match_score(question, image))
        else:
            raw_scores.append(cue_match_score(f"{question} {choice}", image))

    probabilities = _softmax(raw_scores)
    try:
        answer_index = lowered_choices.index(answer.lower())
    except ValueError:
        # If the labeled answer is free text, score cue overlap with that answer.
        return cue_match_score(f"{question} {answer}", image)
    return round(_clip01(probabilities[answer_index]), 6)


def _load_paligemma(weights_dir: str | Path | None = None):
    return load_paligemma(weights_dir)


def _format_prompt(question: str, choices: list[str]) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    prompt = f"answer en Question: {question}\nChoices:\n"
    for index, choice in enumerate(choices):
        prompt += f"{letters[index]}. {choice}\n"
    return prompt


def _inference_context(torch_module: Any):
    """Prefer inference_mode; fall back to no_grad on older torch builds."""
    inference_mode = getattr(torch_module, "inference_mode", None)
    if callable(inference_mode):
        return inference_mode()
    return torch_module.no_grad()


def _drop_training_labels(inputs: Any) -> Any:
    """Strip training labels so a VQA forward pass does not compute loss.

    Transformers 5 PaliGemmaProcessor always returns ``token_type_ids`` and, for
    backward compatibility, also returns ``labels``. Passing those labels with
    ``logits_to_keep=1`` makes causal LM loss compare a one-token logit batch
    against the full sequence length.
    """
    if not hasattr(inputs, "items") or "labels" not in inputs:
        return inputs
    cleaned = {key: value for key, value in inputs.items() if key != "labels"}
    input_type = type(inputs)
    type_name = getattr(input_type, "__name__", "")
    if type_name in {"BatchEncoding", "BatchFeature"}:
        try:
            return input_type(cleaned)
        except Exception:
            return cleaned
    return cleaned


def _forward_last_token_logits(model: Any, inputs: Any) -> Any:
    """Run a VQA forward pass that only materializes last-token logits when supported."""
    forward_inputs = _drop_training_labels(inputs)
    try:
        return model(**forward_inputs, logits_to_keep=1)
    except TypeError:
        LOGGER.debug("PaliGemma forward does not accept logits_to_keep; using full-sequence logits")
        return model(**forward_inputs)


def _last_token_logits(logits: Any) -> Any:
    """Return the last-token logit row from full-sequence or already-sliced logits."""
    ndim = getattr(logits, "ndim", None)
    if ndim is None:
        shape = getattr(logits, "shape", None)
        ndim = len(shape) if shape is not None else 3
    if int(ndim) >= 3:
        return logits[:, -1, :]
    return logits


def _release_tensors(*values: Any) -> None:
    for value in values:
        if value is None:
            continue
        if isinstance(value, dict):
            value.clear()
        del value


def paligemma_question_score(
    image: Image.Image,
    item: dict[str, Any],
    weights_dir: str | Path | None = None,
) -> float | None:
    bundle = _load_paligemma(weights_dir)
    if bundle is None:
        return None
    torch = bundle["torch"]
    processor = bundle["processor"]
    model = bundle["model"]
    inputs = None
    outputs = None
    logits = None
    last_logits = None
    selected = None
    probabilities = None
    try:
        choices = [str(choice) for choice in (item.get("choices") or ["yes", "no"])]
        answer = str(item.get("answer") or choices[0])
        prompt = _format_prompt(str(item.get("question") or ""), choices)
        inputs = processor(images=image.convert("RGB"), text=prompt, return_tensors="pt")
        inputs = prepare_model_inputs(inputs, model, torch, dtype=bundle.get("dtype"))
        with _inference_context(torch):
            outputs = _forward_last_token_logits(model, inputs)
            last_logits = _last_token_logits(outputs.logits)
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        letter_ids: list[int] = []
        for index in range(len(choices)):
            token_ids = processor.tokenizer.encode(letters[index], add_special_tokens=False)
            if token_ids:
                letter_ids.append(int(token_ids[0]))
        if not letter_ids:
            return None
        selected = last_logits[0, letter_ids]
        probabilities = torch.softmax(selected, dim=-1)
        try:
            answer_index = [choice.lower() for choice in choices].index(answer.lower())
        except ValueError:
            answer_index = 0
        if answer_index >= len(probabilities):
            return None
        return round(_clip01(float(probabilities[answer_index].item())), 6)
    except Exception:
        LOGGER.exception("PaliGemma VQA inference failed; falling back to proxy scores")
        return None
    finally:
        _release_tensors(outputs, logits, last_logits, selected, probabilities, inputs)


def missing_vqa_models(weights_dir: str | Path | None = None) -> list[str]:
    return missing_ocr_models(weights_dir)


def score_vqa(
    image: Image.Image | np.ndarray,
    questions: list[dict[str, Any]] | None,
    description: str = "",
    item_id: str = "",
    weights_dir: str | Path | None = None,
) -> dict[str, Any]:
    items = list(questions or [])
    used_fallback_questions = False
    if not items:
        items = questions_from_description(description, item_id=item_id)
        used_fallback_questions = True

    missing = missing_vqa_models(weights_dir)
    pil_image = image if isinstance(image, Image.Image) else Image.fromarray(_as_rgb_array(image))
    per_question: list[dict[str, Any]] = []
    source = "proxy"
    use_model = not missing
    for item in items:
        model_score = paligemma_question_score(pil_image, item, weights_dir) if use_model else None
        if model_score is None:
            score = proxy_question_score(pil_image, item)
            item_source = "proxy"
        else:
            score = model_score
            item_source = "paligemma"
            source = "paligemma"
        per_question.append(
            {
                "question": item.get("question"),
                "choices": item.get("choices"),
                "answer": item.get("answer"),
                "score": score,
                "source": item_source,
            }
        )

    mean_score = float(sum(item["score"] for item in per_question) / max(len(per_question), 1))
    if per_question and all(item["source"] == "paligemma" for item in per_question):
        source = "paligemma"
    else:
        source = "proxy"
    return {
        "score": round(_clip01(mean_score), 6),
        "source": source,
        "questions": per_question,
        "used_fallback_questions": used_fallback_questions,
        "missing_models": missing if source == "proxy" else [],
    }


def resolve_questions_path(
    explicit: str | Path | None,
    descriptions_path: str | Path | None = None,
) -> Path | None:
    if explicit:
        path = Path(explicit)
        return path if path.exists() else path
    candidates: list[Path] = []
    if descriptions_path:
        parent = Path(descriptions_path).resolve().parent
        candidates.extend(
            [
                parent / "questions.csv",
                parent / "questions.json",
                parent / "questions.parquet",
            ]
        )
    env_data = os.environ.get("PICGEN_DATA")
    if env_data:
        data_root = Path(env_data)
        candidates.extend(
            [
                data_root / "questions.csv",
                data_root / "official" / "questions.csv",
            ]
        )
    project_official = Path(__file__).resolve().parents[3] / "data" / "official"
    candidates.extend(
        [
            project_official / "questions.csv",
            project_official / "questions.json",
            project_official / "questions.parquet",
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None
