"""Building blocks every streaming stage shares: block size, parameter ramps, a stateful filter."""
from __future__ import annotations

from typing import Protocol

import numpy as np
from scipy.signal import sosfilt

QUANTUM = 128          # every stage processes blocks whose length is a multiple of this


class Stage(Protocol):
    latency: int                                   # frames this stage delays the signal

    def process(self, block: np.ndarray) -> np.ndarray: ...   # float64 (n, ch), n % QUANTUM == 0

    def reset(self) -> None: ...


class Ramp:
    """A value that moves linearly to a new target over `ramp_frames` (no zipper noise)."""

    def __init__(self, value: float, ramp_frames: int) -> None:
        self.ramp_frames = max(1, int(ramp_frames))
        self.value = float(value)
        self.target = float(value)
        self.active = False
        self._step = 0.0
        self._left = 0

    def set(self, target: float) -> None:
        self.target = float(target)
        if self.target == self.value:
            self.active, self._left = False, 0
            return
        self._left = self.ramp_frames
        self._step = (self.target - self.value) / self.ramp_frames
        self.active = True

    def take(self, n: int) -> np.ndarray:
        out = np.empty(n)
        k = min(n, self._left)
        if k:
            out[:k] = self.value + self._step * np.arange(1, k + 1)
            self._left -= k
            self.value = out[k - 1]
            if self._left == 0:
                out[k - 1] = self.value = self.target
                self.active = False
        out[k:] = self.value
        return out


class StreamSOS:
    """Second-order sections applied block by block, with the filter state carried over."""

    latency = 0

    def __init__(self, sos: np.ndarray, channels: int) -> None:
        self.channels = channels
        self.sos = np.asarray(sos, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        self._zi = np.zeros((self.sos.shape[0], 2, self.channels))

    def set_sos(self, sos: np.ndarray) -> None:
        """New coefficients; the state is kept when the number of sections is unchanged."""
        sos = np.asarray(sos, dtype=np.float64)
        keep = sos.shape[0] == self.sos.shape[0]
        self.sos = sos
        if not keep:
            self.reset()

    def process(self, block: np.ndarray) -> np.ndarray:
        out, self._zi = sosfilt(self.sos, block, axis=0, zi=self._zi)
        return out


def run_stage(stage: Stage, samples: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """Feed `samples` through a fresh stage in `chunk`-sized pieces and return exactly len(samples)
    frames aligned with the input (the stage's latency is flushed and removed)."""
    if chunk % QUANTUM:
        raise ValueError(f"chunk must be a multiple of {QUANTUM}")
    x = np.asarray(samples, dtype=np.float64)
    n = x.shape[0]
    total = -(-(n + stage.latency) // QUANTUM) * QUANTUM
    padded = np.zeros((total, x.shape[1]))
    padded[:n] = x
    out = np.vstack([stage.process(padded[i:i + chunk]) for i in range(0, total, chunk)])
    return out[stage.latency:stage.latency + n]
