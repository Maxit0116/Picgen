import logging
import threading
import time

from picgen.model import Model
from picgen.runtime.timeout import (
    Deadline,
    run_with_timeout,
    run_with_timeout_status,
    timeout_worker_ident,
    wait_for_timeout_worker,
)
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
    assert wait_for_timeout_worker(timeout=3.0) is True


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


def test_timeout_helper_reuses_one_worker_thread():
    idents: list[int | None] = []

    def record() -> str:
        idents.append(threading.get_ident())
        return "ok"

    assert run_with_timeout(record, 1.0, "fallback") == ("ok", False)
    first_worker = timeout_worker_ident()
    assert run_with_timeout(record, 1.0, "fallback") == ("ok", False)
    assert timeout_worker_ident() == first_worker
    assert idents[0] == idents[1] == first_worker
    assert first_worker != threading.get_ident()


def test_timeout_helper_serializes_after_a_timed_out_worker():
    started_second = {"at": None}

    def slow() -> str:
        time.sleep(0.6)
        return "slow"

    def second() -> str:
        started_second["at"] = time.perf_counter()
        return "second"

    value, status = run_with_timeout_status(slow, 0.1, "fallback")
    assert status == "timeout"
    assert value == "fallback"
    timeout_returned = time.perf_counter()
    result, failed = run_with_timeout(second, 1.0, "fallback")
    assert failed is False
    assert result == "second"
    assert started_second["at"] is not None
    assert started_second["at"] >= timeout_returned
    assert wait_for_timeout_worker(timeout=1.0) is True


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


def test_predict_never_raises_when_backend_breaks(monkeypatch, caplog):
    model = Model(backend="template", timeout_seconds=5)

    def explode(*_args, **_kwargs):
        raise ValueError("backend-broken")

    monkeypatch.setattr(model, "_call_backend", explode)

    with caplog.at_level(logging.ERROR, logger="picgen.model"):
        svg = model.predict("a purple forest at dusk")

    SVGConstraints().validate_svg(svg)
    assert svg == DEFAULT_SVG
    assert "backend-broken" in caplog.text


def test_predict_does_not_spawn_a_thread_per_call():
    model = Model(backend="template", timeout_seconds=5)
    baseline = threading.active_count()
    idents: list[int] = []

    original = model._backend.generate

    def tracking_generate(description: str, questions=None) -> str:
        idents.append(threading.get_ident())
        return original(description)

    model._backend.generate = tracking_generate  # type: ignore[method-assign]
    for index in range(8):
        svg = model.predict(f"a snowy plain variant {index}")
        SVGConstraints().validate_svg(svg)

    assert idents
    assert all(ident == threading.get_ident() for ident in idents)
    assert threading.active_count() <= baseline + 1


def test_deadline_expires_after_budget():
    deadline = Deadline(0.05)
    assert deadline.expired() is False
    time.sleep(0.06)
    assert deadline.expired() is True
    assert Deadline(0).expired() is True
