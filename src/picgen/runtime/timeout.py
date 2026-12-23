"""Run a callable with a wall-clock timeout and a fallback value."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from typing import TypeVar

T = TypeVar("T")


def run_with_timeout(fn: Callable[[], T], timeout_seconds: float, fallback: T) -> tuple[T, bool]:
    if timeout_seconds <= 0:
        return fallback, True
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(fn)
        try:
            return future.result(timeout=timeout_seconds), False
        except FuturesTimeout:
            return fallback, True
        except Exception:
            return fallback, True
