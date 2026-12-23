"""Run a callable with a wall-clock timeout and a fallback value."""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from typing import TypeVar

LOGGER = logging.getLogger("picgen.runtime.timeout")

T = TypeVar("T")


def run_with_timeout(fn: Callable[[], T], timeout_seconds: float, fallback: T) -> tuple[T, bool]:
    if timeout_seconds <= 0:
        LOGGER.warning(
            "timeout_seconds=%s is non-positive; returning fallback immediately",
            timeout_seconds,
        )
        return fallback, True

    # Do not use `with ThreadPoolExecutor(...)`: exiting the context manager calls
    # shutdown(wait=True), which keeps the caller blocked until the worker finishes
    # even after future.result(timeout=...) has already raised.
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="picgen-timeout")
    try:
        future = executor.submit(fn)
        try:
            return future.result(timeout=timeout_seconds), False
        except FuturesTimeout:
            LOGGER.warning(
                "callable timed out after %.3fs; returning fallback without waiting for the worker",
                timeout_seconds,
            )
            future.cancel()
            return fallback, True
        except Exception:
            LOGGER.exception("callable raised; returning fallback")
            return fallback, True
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
