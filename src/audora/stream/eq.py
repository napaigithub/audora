"""Streaming EQ: a high-pass and a list of bands whose gains can move smoothly while audio plays."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from audora.dsp.eq import EqBand
from audora.dsp.filters import design_biquad
from audora.stream.core import Ramp, StreamSOS

_SUB_BLOCK = 32          # while a gain ramps, coefficients are refreshed this often
_FLAT = np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]])


class StreamEQ:
    latency = 0

    def __init__(self, sr: int, channels: int, bands: Sequence[EqBand],
                 highpass_hz: float = 25.0, ramp_ms: float = 30.0) -> None:
        self.sr, self.channels = sr, channels
        self.bands = list(bands)
        frames = max(1, int(round(ramp_ms * 1e-3 * sr)))
        self._ramps = [Ramp(b.gain_db, frames) for b in self.bands]
        self._inert = [b.f0 >= 0.45 * sr for b in self.bands]        # too close to Nyquist: left flat
        self._highpass = design_biquad("highpass", highpass_hz, sr)
        self._filter = StreamSOS(self._sos(), channels)

    def _row(self, i: int) -> np.ndarray:
        b = self.bands[i]
        if self._inert[i]:
            return _FLAT
        return design_biquad(b.kind, b.f0, self.sr, self._ramps[i].value, b.q)

    def _sos(self) -> np.ndarray:
        return np.vstack([self._highpass] + [self._row(i) for i in range(len(self.bands))])

    def set_gains(self, gains_db: Sequence[float]) -> None:
        for ramp, gain in zip(self._ramps, gains_db):
            ramp.set(gain)

    def gains(self) -> tuple[float, ...]:
        return tuple(r.value for r in self._ramps)

    def reset(self) -> None:
        self._filter.reset()

    def process(self, block: np.ndarray) -> np.ndarray:
        if not any(r.active for r in self._ramps):
            return self._filter.process(block)
        out = np.empty_like(block)
        for start in range(0, block.shape[0], _SUB_BLOCK):
            for ramp in self._ramps:
                if ramp.active:
                    ramp.take(_SUB_BLOCK)
            self._filter.set_sos(self._sos())
            out[start:start + _SUB_BLOCK] = self._filter.process(block[start:start + _SUB_BLOCK])
        return out
