"""Run a callable with a wall-clock timeout and a fallback value."""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from typing import TypeVar

LOGGER = logging.getLogger("picgen.runtime.timeout")

T = TypeVar("T")

TIMEOUT_STATUS_OK = "ok"
TIMEOUT_STATUS_TIMEOUT = "timeout"
TIMEOUT_STATUS_ERROR = "error"


def run_with_timeout_status(
    fn: Callable[[], T], timeout_seconds: float, fallback: T
) -> tuple[T, str]:
    """Run ``fn`` and distinguish success, timeout, and worker exceptions."""
    if timeout_seconds <= 0:
        LOGGER.warning(
            "timeout_seconds=%s is non-positive; returning fallback immediately",
            timeout_seconds,
        )
        return fallback, TIMEOUT_STATUS_TIMEOUT

    # Do not use `with ThreadPoolExecutor(...)`: exiting the context manager calls
    # shutdown(wait=True), which keeps the caller blocked until the worker finishes
    # even after future.result(timeout=...) has already raised.
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="picgen-timeout")
    future = None
    try:
        future = executor.submit(fn)
        try:
            return future.result(timeout=timeout_seconds), TIMEOUT_STATUS_OK
        except FuturesTimeout:
            LOGGER.warning(
                "callable timed out after %.3fs; returning fallback without waiting for the worker",
                timeout_seconds,
            )
            future.cancel()
            return fallback, TIMEOUT_STATUS_TIMEOUT
        except Exception:
            LOGGER.exception("callable raised; returning fallback")
            return fallback, TIMEOUT_STATUS_ERROR
    finally:
        # Successful and failed workers have already finished; wait so the
        # non-daemon pool thread is reaped before the next predict() call.
        # Timed-out workers are still running, so wait=False keeps the caller
        # from blocking past the deadline.
        worker_done = future is not None and future.done()
        executor.shutdown(wait=worker_done, cancel_futures=True)


def run_with_timeout(fn: Callable[[], T], timeout_seconds: float, fallback: T) -> tuple[T, bool]:
    value, status = run_with_timeout_status(fn, timeout_seconds, fallback)
    return value, status != TIMEOUT_STATUS_OK
