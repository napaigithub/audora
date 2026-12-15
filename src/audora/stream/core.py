"""Building blocks every streaming stage shares: block size, parameter ramps, a stateful filter."""
from __future__ import annotations

from typing import Protocol

import numpy as np
from scipy.signal import sosfilt

def _check_kernel(kernel) -> bool:
    """True when a low-level filter kernel gives exactly what SciPy's public sosfilt gives, on a small
    test signal with a carried-over state. Guards against a SciPy that keeps the private function but
    changes its arguments or its state layout."""
    try:
        rng = np.random.default_rng(7)
        sos = np.array([[0.2, 0.4, 0.2, 1.0, -0.3, 0.1], [0.9, -1.2, 0.5, 1.0, -0.4, 0.2]])
        x = rng.standard_normal((2, 64))
        expected = sosfilt(sos, x, axis=-1)
        got, zi = x.copy(), np.zeros((2, 2, 2))
        kernel(sos, got, zi)
        first = np.array_equal(np.isfinite(got), np.isfinite(expected)) and np.allclose(got, expected, atol=1e-12)
        more = rng.standard_normal((2, 64))                         # the state must carry over correctly too
        expected2, _ = sosfilt(sos, more, axis=-1, zi=sosfilt_zi_like(sos, x))
        got2 = more.copy()
        kernel(sos, got2, zi)
        return bool(first and np.allclose(got2, expected2, atol=1e-12))
    except Exception:
        return False


def sosfilt_zi_like(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The filter state (public layout (sections, channels, 2)) left behind by filtering x from rest."""
    zi = np.zeros((sos.shape[0], x.shape[0], 2))
    _, zi = sosfilt(sos, x, axis=-1, zi=zi)
    return zi


try:        # SciPy's own low-level filter loop; calling it directly skips ~20 us of argument checks per call
    from scipy.signal._sosfilt import _sosfilt as _kernel_candidate
except Exception:  # pragma: no cover - a SciPy without it simply uses the public function
    _kernel_candidate = None
_KERNEL = _kernel_candidate if _kernel_candidate is not None and _check_kernel(_kernel_candidate) else None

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
    """Second-order sections applied block by block, with the filter state carried over.

    The state is kept as (channels, sections, 2), the layout of SciPy's low-level kernel."""

    latency = 0

    def __init__(self, sos: np.ndarray, channels: int) -> None:
        self.channels = channels
        self.sos = np.ascontiguousarray(sos, dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        self._zi = np.zeros((self.channels, self.sos.shape[0], 2))

    def set_sos(self, sos: np.ndarray) -> None:
        """New coefficients; the state is kept when the number of sections is unchanged."""
        sos = np.ascontiguousarray(sos, dtype=np.float64)
        keep = sos.shape[0] == self.sos.shape[0]
        self.sos = sos
        if not keep:
            self.reset()

    def process(self, block: np.ndarray) -> np.ndarray:
        if _KERNEL is not None:
            x = np.array(block.T, dtype=np.float64, order="C")        # (channels, frames), a copy
            _KERNEL(self.sos, x, self._zi)
            return x.T
        zi = np.ascontiguousarray(self._zi.transpose(1, 2, 0))        # public layout (sections, 2, channels)
        out, zi = sosfilt(self.sos, block, axis=0, zi=zi)
        self._zi = np.ascontiguousarray(zi.transpose(2, 0, 1))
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
