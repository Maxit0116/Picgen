"""PaliGemma VQA should request last-token logits and fall back cleanly."""

from __future__ import annotations

from types import SimpleNamespace

from PIL import Image

from picgen.eval.vqa import paligemma_question_score


class _FakeLogits:
    def __init__(self, sliced: bool = False):
        self.sliced = sliced
        self.ndim = 2 if sliced else 3

    def __getitem__(self, index):
        return self

    def __len__(self):
        return 2

    def item(self):
        return 0.91


class _RecordingModel:
    def __init__(self, *, reject_logits_to_keep: bool = False, sliced_logits: bool = False):
        self.reject_logits_to_keep = reject_logits_to_keep
        self.sliced_logits = sliced_logits
        self.calls: list[dict] = []
        self.inference_entered = 0

    def __call__(self, **inputs):
        self.calls.append(dict(inputs))
        if self.reject_logits_to_keep and "logits_to_keep" in inputs:
            raise TypeError("forward() got an unexpected keyword argument 'logits_to_keep'")
        return SimpleNamespace(logits=_FakeLogits(sliced=self.sliced_logits or inputs.get("logits_to_keep") == 1))


class _InferenceMode:
    def __init__(self, owner: _RecordingModel):
        self.owner = owner

    def __enter__(self):
        self.owner.inference_entered += 1
        return self

    def __exit__(self, *_args):
        return False


class _FakeTorch:
    def inference_mode(self):
        return _InferenceMode(self.model)

    def no_grad(self):
        return _InferenceMode(self.model)

    def softmax(self, values, dim=-1):
        return values


class _FakeProcessor:
    def __init__(self, *, include_labels: bool = False, sequence_length: int = 4):
        self.include_labels = include_labels
        self.sequence_length = sequence_length
        self.tokenizer = SimpleNamespace(encode=lambda letter, add_special_tokens=False: [7])

    def __call__(self, images=None, text=None, return_tensors=None):
        payload = {
            "input_ids": SimpleNamespace(shape=(1, self.sequence_length)),
            "pixel_values": SimpleNamespace(),
        }
        if self.include_labels:
            # Transformers 5 always returns token_type_ids and BC labels, even
            # when no suffix is passed. Inference labels are prefix-masked -100s.
            payload["token_type_ids"] = SimpleNamespace(shape=(1, self.sequence_length))
            payload["labels"] = SimpleNamespace(shape=(1, self.sequence_length))
        return payload


class _LossPathModel(_RecordingModel):
    """Mimic PaliGemmaForConditionalGeneration: labels + sliced logits compute loss."""

    def __call__(self, **inputs):
        labels = inputs.get("labels")
        logits_to_keep = inputs.get("logits_to_keep")
        if labels is not None and logits_to_keep == 1:
            target_batch = int(getattr(labels, "shape", (1, 1058))[-1])
            raise ValueError(
                f"Expected input batch_size (1) to match target batch_size ({target_batch})."
            )
        return super().__call__(**inputs)


def _bundle(model: _RecordingModel, processor: _FakeProcessor | None = None) -> dict:
    torch_module = _FakeTorch()
    torch_module.model = model
    return {
        "torch": torch_module,
        "processor": processor or _FakeProcessor(),
        "model": model,
        "dtype": None,
    }


def test_paligemma_vqa_passes_logits_to_keep(monkeypatch):
    model = _RecordingModel()
    monkeypatch.setattr("picgen.eval.vqa._load_paligemma", lambda weights_dir=None: _bundle(model))
    monkeypatch.setattr("picgen.eval.vqa.prepare_model_inputs", lambda inputs, model, torch, dtype=None: inputs)

    score = paligemma_question_score(
        Image.new("RGB", (16, 16), "white"),
        {"question": "Is the canvas white?", "choices": ["yes", "no"], "answer": "yes"},
    )

    assert score == 0.91
    assert model.calls
    assert model.calls[0]["logits_to_keep"] == 1
    assert model.inference_entered == 1


def test_paligemma_vqa_falls_back_when_logits_to_keep_is_unsupported(monkeypatch):
    model = _RecordingModel(reject_logits_to_keep=True)
    monkeypatch.setattr("picgen.eval.vqa._load_paligemma", lambda weights_dir=None: _bundle(model))
    monkeypatch.setattr("picgen.eval.vqa.prepare_model_inputs", lambda inputs, model, torch, dtype=None: inputs)

    score = paligemma_question_score(
        Image.new("RGB", (16, 16), "white"),
        {"question": "Is the canvas white?", "choices": ["yes", "no"], "answer": "yes"},
    )

    assert score == 0.91
    assert len(model.calls) == 2
    assert model.calls[0]["logits_to_keep"] == 1
    assert "logits_to_keep" not in model.calls[1]


def test_paligemma_vqa_drops_processor_labels_before_last_token_forward(monkeypatch):
    """Transformers 5 inference inputs include labels; those must not enter the loss path."""
    model = _LossPathModel()
    processor = _FakeProcessor(include_labels=True, sequence_length=1058)
    monkeypatch.setattr(
        "picgen.eval.vqa._load_paligemma",
        lambda weights_dir=None: _bundle(model, processor),
    )
    monkeypatch.setattr("picgen.eval.vqa.prepare_model_inputs", lambda inputs, model, torch, dtype=None: inputs)

    score = paligemma_question_score(
        Image.new("RGB", (16, 16), "white"),
        {"question": "Is the canvas white?", "choices": ["yes", "no"], "answer": "yes"},
    )

    assert score == 0.91
    assert model.calls
    assert model.calls[0]["logits_to_keep"] == 1
    assert "labels" not in model.calls[0]
    assert "token_type_ids" in model.calls[0]
    assert model.inference_entered == 1


def test_paligemma_vqa_drops_labels_when_full_sequence_logits_are_required(monkeypatch):
    model = _LossPathModel(reject_logits_to_keep=True)
    processor = _FakeProcessor(include_labels=True, sequence_length=1049)
    monkeypatch.setattr(
        "picgen.eval.vqa._load_paligemma",
        lambda weights_dir=None: _bundle(model, processor),
    )
    monkeypatch.setattr("picgen.eval.vqa.prepare_model_inputs", lambda inputs, model, torch, dtype=None: inputs)

    score = paligemma_question_score(
        Image.new("RGB", (16, 16), "white"),
        {"question": "Is the canvas white?", "choices": ["yes", "no"], "answer": "yes"},
    )

    assert score == 0.91
    assert len(model.calls) == 2
    assert model.calls[0]["logits_to_keep"] == 1
    assert "labels" not in model.calls[0]
    assert "logits_to_keep" not in model.calls[1]
    assert "labels" not in model.calls[1]
