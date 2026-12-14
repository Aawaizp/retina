"""Bounded background requests for NPC decisions.

Workers only receive JSON snapshots and return proposals. The simulation thread
must validate and apply each proposal against the current store state.
"""

import json
import threading
from concurrent.futures import ThreadPoolExecutor


class QueueFull(RuntimeError):
    """No request slot is currently available."""


class QueueClosed(RuntimeError):
    """The decision queue has been shut down."""


class DecisionQueue:
    def __init__(self, worker, max_workers=1, max_pending=4):
        if not callable(worker):
            raise TypeError("worker must be callable")
        if (type(max_workers) is not int or type(max_pending) is not int
                or max_workers < 1 or max_pending < max_workers):
            raise ValueError("max_pending must be at least max_workers, both positive integers")
        self._worker = worker
        self._slots = threading.BoundedSemaphore(max_pending)
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="npc-decision")
        self._lock = threading.Lock()
        self._closed = threading.Event()

    def submit(self, context, options):
        """Submit a detached JSON snapshot; return a Future or raise QueueFull.

        A completed future is only a proposal. The caller must check its run and
        shopper identity and revalidate stock, prices and budget before use.
        """
        snapshot = json.dumps([context, options], allow_nan=False, ensure_ascii=False)
        with self._lock:
            if self._closed.is_set():
                raise QueueClosed("decision queue is closed")
            if not self._slots.acquire(blocking=False):
                raise QueueFull("decision queue is full")
            try:
                future = self._executor.submit(self._run, snapshot)
            except BaseException:
                self._slots.release()
                raise
            future.add_done_callback(lambda done: self._slots.release() if done.cancelled() else None)
            return future

    def _run(self, snapshot):
        try:
            context, options = json.loads(snapshot)
            result = self._worker(context, options)
            if self._closed.is_set():
                raise QueueClosed("decision completed after queue closed")
            return result
        finally:
            self._slots.release()

    def close(self, wait=True):
        """Reject new submissions and cancel work not yet started.

        Closing cannot interrupt a running Python or network call. With wait=False,
        that call may finish in the background; its proposal must not be applied.
        """
        with self._lock:
            if self._closed.is_set():
                return
            self._closed.set()
        self._executor.shutdown(wait=wait, cancel_futures=True)
