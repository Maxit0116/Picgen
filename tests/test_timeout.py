import logging
import time

from picgen.model import Model
from picgen.runtime.timeout import run_with_timeout
from picgen.svg.constraints import SVGConstraints
from picgen.svg.fallback import DEFAULT_SVG


def test_timeout_returns_near_threshold_without_waiting_for_worker():
    def slow() -> str:
        time.sleep(2.0)
        return "done"

    started = time.perf_counter()
    value, failed = run_with_timeout(slow, 0.2, "fallback")
    elapsed = time.perf_counter() - started

    assert failed is True
    assert value == "fallback"
    assert elapsed < 1.0


def test_timeout_logs_exception_reason_and_stack(caplog):
    def boom() -> str:
        raise RuntimeError("kaboom-timeout-worker")

    with caplog.at_level(logging.ERROR, logger="picgen.runtime.timeout"):
        value, failed = run_with_timeout(boom, 1.0, "fallback")

    assert failed is True
    assert value == "fallback"
    assert "kaboom-timeout-worker" in caplog.text
    assert "callable raised" in caplog.text


def test_successful_call_is_not_marked_failed():
    value, failed = run_with_timeout(lambda: "ok", 1.0, "fallback")
    assert failed is False
    assert value == "ok"


def test_predict_logs_backend_exception_and_returns_valid_svg(caplog):
    model = Model(backend="template", timeout_seconds=5)

    def boom(description: str) -> str:
        raise RuntimeError("predict-backend-failed")

    model._backend.generate = boom  # type: ignore[method-assign]

    with caplog.at_level(logging.ERROR):
        svg = model.predict("a snowy plain")

    SVGConstraints().validate_svg(svg)
    assert svg == DEFAULT_SVG
    assert "predict-backend-failed" in caplog.text


def test_predict_never_raises_when_timeout_helper_breaks(monkeypatch, caplog):
    model = Model(backend="template", timeout_seconds=5)

    def explode(*_args, **_kwargs):
        raise ValueError("timeout-helper-broken")

    monkeypatch.setattr("picgen.model.run_with_timeout_status", explode)

    with caplog.at_level(logging.ERROR, logger="picgen.model"):
        svg = model.predict("a purple forest at dusk")

    SVGConstraints().validate_svg(svg)
    assert svg == DEFAULT_SVG
    assert "timeout-helper-broken" in caplog.text
