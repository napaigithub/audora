"""Three-way Linkwitz-Riley crossover whose bands sum back to an all-pass copy of the input."""
from __future__ import annotations

import numpy as np

from audora.dsp.filters import lr4_sos
from audora.stream.core import StreamSOS


class StreamCrossover3:
    def __init__(self, sr: int, channels: int, f1: float, f2: float) -> None:
        self.sr, self.channels = sr, channels
        self._filters = [StreamSOS(sos, channels) for sos in self._designs(f1, f2)]

    def _designs(self, f1: float, f2: float) -> list[np.ndarray]:
        sr = self.sr
        # order: low = LP1(x); rest = HP1(x); low through LP2 and HP2 (so it shares the all-pass);
        # mid = LP2(rest); high = HP2(rest)
        return [lr4_sos("lowpass", f1, sr), lr4_sos("highpass", f1, sr),
                lr4_sos("lowpass", f2, sr), lr4_sos("highpass", f2, sr),
                lr4_sos("lowpass", f2, sr), lr4_sos("highpass", f2, sr)]

    def retune(self, f1: float, f2: float) -> None:
        for flt, sos in zip(self._filters, self._designs(f1, f2)):
            flt.set_sos(sos)

    def reset(self) -> None:
        for flt in self._filters:
            flt.reset()

    def split(self, block: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lp1, hp1, low_lp2, low_hp2, mid_lp2, high_hp2 = self._filters
        low, rest = lp1.process(block), hp1.process(block)
        return low_lp2.process(low) + low_hp2.process(low), mid_lp2.process(rest), high_hp2.process(rest)
