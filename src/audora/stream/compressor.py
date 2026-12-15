"""Streaming compressor (one band). The multiband version is added in the next task."""
from __future__ import annotations

import math

import numpy as np

from audora.dsp.dynamics import BandComp
from audora.stream.core import QUANTUM, Ramp

_DETECTOR = 32            # the level detector works on blocks of this many frames
_MAKEUP_RAMP_S = 0.030


class StreamCompressor:
    latency = 0

    def __init__(self, sr: int, channels: int, comp: BandComp) -> None:
        self.sr, self.channels = sr, channels
        self._makeup = Ramp(comp.makeup_db, int(round(_MAKEUP_RAMP_S * sr)))
        self.last_gain_db = 0.0
        self.set_params(comp)
        self.reset()

    def set_params(self, comp: BandComp) -> None:
        self._comp = comp
        rate = self.sr / _DETECTOR
        self._att = math.exp(-1.0 / (comp.attack_ms * 1e-3 * rate))
        self._rel = math.exp(-1.0 / (comp.release_ms * 1e-3 * rate))
        self._makeup.set(comp.makeup_db)

    def reset(self) -> None:
        self._prev_peak = 0.0
        self._g = 0.0                 # smoothed gain reduction in dB at the end of the last detector block
        self.last_gain_db = 0.0

    def process(self, block: np.ndarray) -> np.ndarray:
        n = block.shape[0]
        assert n % QUANTUM == 0
        nb = n // _DETECTOR
        peaks = np.abs(block).max(axis=1).reshape(nb, _DETECTOR).max(axis=1)
        comp, g, prev = self._comp, self._g, self._prev_peak
        ends = np.empty(nb)
        slope = 1.0 - 1.0 / comp.ratio if comp.ratio > 1.0 else 0.0
        for k, peak in enumerate(peaks.tolist()):
            level_db = 20.0 * math.log10(max(max(peak, prev), 1e-9))
            prev = peak
            target = max(level_db - comp.threshold_db, 0.0) * slope
            c = self._att if target > g else self._rel
            g = c * g + (1.0 - c) * target
            ends[k] = g
        starts = np.concatenate([[self._g], ends[:-1]])
        frac = (np.arange(_DETECTOR) + 1) / _DETECTOR
        reduction = (starts[:, None] + (ends - starts)[:, None] * frac[None, :]).reshape(n)
        self._g, self._prev_peak = g, prev
        self.last_gain_db = float(ends.max())
        gain = 10.0 ** ((self._makeup.take(n) - reduction) / 20.0)
        return block * gain[:, None]
