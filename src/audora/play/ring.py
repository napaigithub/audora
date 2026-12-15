"""A thread-safe ring buffer of audio frames: one thread writes, another reads."""
from __future__ import annotations

import threading

import numpy as np


class RingBuffer:
    def __init__(self, channels: int, capacity_frames: int) -> None:
        self._buf = np.zeros((capacity_frames, channels), dtype=np.float32)
        self._cap = capacity_frames
        self._start = 0                     # index of the oldest frame
        self._count = 0
        self._lock = threading.Lock()

    @property
    def available(self) -> int:
        with self._lock:
            return self._count

    @property
    def free(self) -> int:
        with self._lock:
            return self._cap - self._count

    def clear(self) -> None:
        with self._lock:
            self._start = self._count = 0

    def write(self, x: np.ndarray) -> int:
        """Store as many frames of x as fit; returns how many were accepted."""
        with self._lock:
            n = min(len(x), self._cap - self._count)
            end = (self._start + self._count) % self._cap
            first = min(n, self._cap - end)
            self._buf[end:end + first] = x[:first]
            self._buf[:n - first] = x[first:n]
            self._count += n
            return n

    def read(self, n: int) -> np.ndarray | None:
        """Exactly n frames, or None when fewer are stored."""
        with self._lock:
            if self._count < n:
                return None
            first = min(n, self._cap - self._start)
            out = np.concatenate([self._buf[self._start:self._start + first], self._buf[:n - first]])
            self._start = (self._start + n) % self._cap
            self._count -= n
            return out
