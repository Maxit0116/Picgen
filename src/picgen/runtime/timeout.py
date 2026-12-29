"""Timeout helpers for predict loops.

The Kaggle single-process inference path runs generation on the calling thread
and relies on cooperative ``Deadline`` / ``time_budget_s`` checks. Hard timeout
wrapping remains available for explicit callers, but it reuses one serial
worker and never overlaps a timed-out job with the next call.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, field
from typing import TypeVar

LOGGER = logging.getLogger("picgen.runtime.timeout")

T = TypeVar("T")

TIMEOUT_STATUS_OK = "ok"
TIMEOUT_STATUS_TIMEOUT = "timeout"
TIMEOUT_STATUS_ERROR = "error"


@dataclass
class Deadline:
    """Cooperative wall-clock budget checked between generation stages."""

    timeout_seconds: float
    started: float = field(default_factory=time.perf_counter)

    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def remaining(self) -> float:
        return float(self.timeout_seconds) - self.elapsed()

    def expired(self) -> bool:
        if self.timeout_seconds <= 0:
            return True
        return self.elapsed() >= float(self.timeout_seconds)


class _SerialTimeoutWorker:
    """One daemon worker reused by every hard-timeout call in this process."""

    def __init__(self) -> None:
        self._jobs: queue.Queue[tuple[Callable[[], object], Future] | None] = queue.Queue()
        self._thread = threading.Thread(
            target=self._loop,
            name="picgen-timeout",
            daemon=True,
        )
        self._thread.start()

    def _loop(self) -> None:
        while True:
            item = self._jobs.get()
            if item is None:
                return
            fn, future = item
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(fn())
            except Exception as exc:  # noqa: BLE001 - Future stores the worker error
                future.set_exception(exc)

    def submit(self, fn: Callable[[], T]) -> Future:
        future: Future = Future()
        self._jobs.put((fn, future))
        return future

    @property
    def ident(self) -> int | None:
        return self._thread.ident

    def is_alive(self) -> bool:
        return self._thread.is_alive()


_WORKER_LOCK = threading.Lock()
_CALL_LOCK = threading.Lock()
_WORKER: _SerialTimeoutWorker | None = None
_INFLIGHT: Future | None = None


def _serial_worker() -> _SerialTimeoutWorker:
    global _WORKER
    worker = _WORKER
    if worker is None or not worker.is_alive():
        worker = _SerialTimeoutWorker()
        _WORKER = worker
    return worker


def timeout_worker_ident() -> int | None:
    """Return the reused hard-timeout worker thread id, if it has started."""
    worker = _WORKER
    if worker is None:
        return None
    return worker.ident


def wait_for_timeout_worker(timeout: float | None = None) -> bool:
    """Block until a timed-out worker finishes. Returns True when idle."""
    global _INFLIGHT
    future = _INFLIGHT
    if future is None:
        return True
    try:
        future.result(timeout=timeout)
    except FuturesTimeout:
        return False
    except Exception:
        LOGGER.debug("timed-out worker finished with an error", exc_info=True)
    with _WORKER_LOCK:
        if _INFLIGHT is future:
            _INFLIGHT = None
    return True


def _await_previous_worker() -> None:
    """Serialize hard-timeout jobs so CUDA / Cairo never run concurrently."""
    if _INFLIGHT is None:
        return
    LOGGER.warning(
        "waiting for a previous timed-out worker before starting the next call"
    )
    wait_for_timeout_worker()


def run_with_timeout_status(
    fn: Callable[[], T], timeout_seconds: float, fallback: T
) -> tuple[T, str]:
    """Run ``fn`` on the shared serial worker and distinguish timeout vs error.

    The worker is created once per process. A timed-out call returns ``fallback``
    immediately, and the next call waits for that worker to finish so native
    inference never overlaps.
    """
    global _INFLIGHT
    if timeout_seconds <= 0:
        LOGGER.warning(
            "timeout_seconds=%s is non-positive; returning fallback immediately",
            timeout_seconds,
        )
        return fallback, TIMEOUT_STATUS_TIMEOUT

    with _CALL_LOCK:
        _await_previous_worker()
        with _WORKER_LOCK:
            future = _serial_worker().submit(fn)
            _INFLIGHT = future
        try:
            value = future.result(timeout=timeout_seconds)
        except FuturesTimeout:
            LOGGER.warning(
                "callable timed out after %.3fs; returning fallback without waiting for the worker",
                timeout_seconds,
            )
            future.cancel()
            return fallback, TIMEOUT_STATUS_TIMEOUT
        except Exception:
            LOGGER.exception("callable raised; returning fallback")
            with _WORKER_LOCK:
                if _INFLIGHT is future:
                    _INFLIGHT = None
            return fallback, TIMEOUT_STATUS_ERROR
        with _WORKER_LOCK:
            if _INFLIGHT is future:
                _INFLIGHT = None
        return value, TIMEOUT_STATUS_OK


def run_with_timeout(fn: Callable[[], T], timeout_seconds: float, fallback: T) -> tuple[T, bool]:
    value, status = run_with_timeout_status(fn, timeout_seconds, fallback)
    return value, status != TIMEOUT_STATUS_OK
