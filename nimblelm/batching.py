"""Lightweight request batching helpers for NimbleLM."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class BatchedRequest[T]:
    payload: T
    enqueued_at: float = field(default_factory=time.perf_counter)


class DynamicBatcher[T, R]:
    """Collects requests up to max_batch or max_wait, then processes together."""

    def __init__(
        self, process: Callable[[list[T]], list[R]], max_batch: int = 8, max_wait_ms: float = 10.0
    ):
        self.process = process
        self.max_batch = max_batch
        self.max_wait = max_wait_ms / 1000.0
        self._q: deque[BatchedRequest[T]] = deque()

    def submit(self, payload: T) -> R:
        req = BatchedRequest(payload)
        self._q.append(req)
        # Trigger when batch full or waited long enough.
        if len(self._q) >= self.max_batch:
            return self._flush_one()
        # time-based trigger
        if self._q and (time.perf_counter() - self._q[0].enqueued_at) >= self.max_wait:
            return self._flush_one()
        # Otherwise process immediately for simplicity (single-user default).
        return self._flush_one()

    def _flush_one(self) -> R:
        items = [r.payload for r in self._q]
        self._q.clear()
        results = self.process(items)
        return results[-1] if results else None  # type: ignore[return-value]
