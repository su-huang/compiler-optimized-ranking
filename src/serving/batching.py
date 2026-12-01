"""Bounded adaptive batching. Outputs retain input order; no synthetic predictions."""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Callable


class QueueFullError(RuntimeError):
    pass


@dataclass
class _PendingRequest:
    item: Any
    future: asyncio.Future
    queued_at: float


@dataclass
class AdaptiveBatcher:
    predict_fn: Callable[[list], list]
    max_batch_size: int = 16
    min_window_ms: float = 2.0
    max_window_ms: float = 20.0
    busy_threshold: int = 4
    max_queue_size: int = 64
    _queue: asyncio.Queue = field(init=False)
    _worker_task: Any = field(default=None, init=False)
    _closing: bool = field(default=False, init=False)
    _pending: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        self._queue = asyncio.Queue(maxsize=self.max_queue_size)

    def start(self):
        self._closing = False
        self._worker_task = asyncio.create_task(self._run())

    async def stop(self):
        self._closing = True
        # Settle both collected and queued requests immediately. Let an in-flight
        # to_thread call finish before releasing model resources; threads cannot
        # safely be killed. Wake an idle collector with a sentinel.
        for pending in list(self._pending.values()):
            if not pending.future.done():
                pending.future.set_exception(RuntimeError("Server shutting down"))
        while not self._queue.empty():
            self._queue.get_nowait()
        self._queue.put_nowait(None)
        if self._worker_task:
            await self._worker_task
        while not self._queue.empty():
            self._queue.get_nowait()
        self._pending.clear()

    @property
    def queue_depth(self):
        return self._queue.qsize()

    async def submit(self, item, *, with_metadata=False):
        if self._closing or self._worker_task is None:
            raise RuntimeError("Batcher unavailable")
        future = asyncio.get_running_loop().create_future()
        pending = _PendingRequest(item, future, time.perf_counter())
        try:
            self._queue.put_nowait(pending)
        except asyncio.QueueFull as exc:
            raise QueueFullError("Prediction queue is full") from exc
        self._pending[id(pending)] = pending
        try:
            result, metadata = await future
            return (result, metadata) if with_metadata else result
        finally:
            self._pending.pop(id(pending), None)

    def _current_window_ms(self):
        fraction = min(self.queue_depth / self.busy_threshold, 1)
        return self.max_window_ms - fraction * (self.max_window_ms - self.min_window_ms)

    async def _run(self):
        while not self._closing:
            first = await self._queue.get()
            if first is None:
                return
            batch = [first]
            deadline = time.perf_counter() + self._current_window_ms() / 1000
            while len(batch) < self.max_batch_size and not self._closing:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    pending = await asyncio.wait_for(self._queue.get(), remaining)
                    if pending is None:
                        break
                    batch.append(pending)
                except asyncio.TimeoutError:
                    break
            batch = [p for p in batch if not p.future.done()]
            if not batch or self._closing:
                continue
            dispatched = time.perf_counter()
            try:
                results = await asyncio.to_thread(
                    self.predict_fn, [p.item for p in batch]
                )
                if len(results) != len(batch):
                    raise RuntimeError("Batch output length mismatch")
                for pending, result in zip(batch, results):
                    if not pending.future.done():
                        pending.future.set_result(
                            (
                                result,
                                {
                                    "batch_size": len(batch),
                                    "queue_ms": (dispatched - pending.queued_at) * 1000,
                                },
                            )
                        )
            except Exception as exc:
                for pending in batch:
                    if not pending.future.done():
                        pending.future.set_exception(exc)
