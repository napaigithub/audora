"""Streaming true-peak limiter: a look-ahead gain curve from a 4x-oversampled peak detector."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter1d

from audora.loudness import true_peak_envelope
from audora.stream.core import QUANTUM

_BLOCK = 16                  # the release recursion runs on blocks of this many frames
_CONTEXT = 16                # frames the oversampling filter needs on each side of a frame
_MARGIN_DB = 0.02            # the gain curve is designed this far under the ceiling (safety margin)


class StreamLimiter:
    def __init__(self, sr: int, channels: int, ceiling_dbtp: float = -1.0,
                 lookahead_ms: float = 5.0, release_ms: float = 80.0) -> None:
        self.sr, self.channels = sr, channels
        half = 8 * max(2, int(round(lookahead_ms * 1e-3 * sr / 8)))
        self.latency = 2 * half                    # a multiple of 16, so release blocks stay aligned
        self._h = half - _CONTEXT // 2             # half-width of each of the two smoothing windows
        self._rel = math.exp(-1.0 / (release_ms * 1e-3 * sr / _BLOCK))
        self._ceiling_db = ceiling_dbtp
        self.max_gain_reduction_db = 0.0
        self.reset()

    def set_ceiling(self, ceiling_dbtp: float) -> None:
        self._ceiling_db = ceiling_dbtp

    def reset_stats(self) -> None:
        self.max_gain_reduction_db = 0.0

    def reset(self) -> None:
        pad = self.latency + 2 * self._h + 2 * _CONTEXT + 8
        self._x = np.zeros((pad, self.channels))     # the stream is treated as preceded by silence
        self._x0 = -pad                              # absolute frame index of self._x[0]
        self._emitted = 0
        self._held = 1.0

    def process(self, block: np.ndarray) -> np.ndarray:
        n, h = block.shape[0], self._h
        assert n % QUANTUM == 0
        self._x = np.vstack([self._x, block])
        u0 = self._emitted - self.latency            # output frame t carries input frame t - latency
        u1 = u0 + n - 1
        lo, hi = u0 - 2 * h - 1, u1 + 2 * h          # frames whose true-peak envelope is needed
        start = lo - _CONTEXT - self._x0
        env = true_peak_envelope(self._x[start:])[_CONTEXT:_CONTEXT + (hi - lo + 1)]
        env = np.maximum(env[1:], env[:-1])          # protect both sides of each frame
        ceiling = 10.0 ** ((self._ceiling_db - _MARGIN_DB) / 20.0)
        needed = np.minimum(1.0, ceiling / np.maximum(env, 1e-12))
        width = 2 * h + 1
        smooth = uniform_filter1d(minimum_filter1d(needed, width, mode="nearest"), width, mode="nearest")
        smooth = smooth[2 * h:2 * h + n]

        # release: the gain may recover only slowly (exponential), one step per 16-frame block
        blocks = smooth.reshape(n // _BLOCK, _BLOCK).min(axis=1)
        ends = np.empty(blocks.shape[0])
        held = self._held
        for k, b in enumerate(blocks.tolist()):
            held = min(b, 1.0 - (1.0 - held) * self._rel)
            ends[k] = held
        starts = np.concatenate([[self._held], ends[:-1]])
        frac = (np.arange(_BLOCK) + 1) / _BLOCK
        ramp = (starts[:, None] + (ends - starts)[:, None] * frac[None, :]).reshape(n)
        self._held = held
        gain = np.minimum(ramp, smooth)

        a = u0 - self._x0
        out = self._x[a:a + n] * gain[:, None]
        self.max_gain_reduction_db = max(self.max_gain_reduction_db, float(-20.0 * math.log10(gain.min())))
        keep = u1 - 2 * h - 4 * _CONTEXT - self._x0
        if keep > 0:
            self._x, self._x0 = self._x[keep:], self._x0 + keep
        self._emitted += n
        return out
