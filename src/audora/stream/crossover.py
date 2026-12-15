"""Three-way Linkwitz-Riley crossover whose bands sum back to an all-pass copy of the input."""
from __future__ import annotations

import numpy as np

from audora.dsp.filters import lr4_sos
from audora.stream.core import StreamSOS


def lr4_allpass(lr4_lowpass: np.ndarray) -> np.ndarray:
    """The second-order all-pass with the same poles as an LR4 crossover point. For Linkwitz-Riley 4,
    low-pass + high-pass equals this all-pass exactly, so high-pass = all-pass - low-pass (one filter
    section instead of two)."""
    a1, a2 = lr4_lowpass[0, 4], lr4_lowpass[0, 5]
    return np.array([[a2, a1, 1.0, 1.0, a1, a2]])


class StreamCrossover3:
    def __init__(self, sr: int, channels: int, f1: float, f2: float) -> None:
        self.sr, self.channels = sr, channels
        self._filters = [StreamSOS(sos, channels) for sos in self._designs(f1, f2)]

    def _designs(self, f1: float, f2: float) -> list[np.ndarray]:
        lp1, lp2 = lr4_sos("lowpass", f1, self.sr), lr4_sos("lowpass", f2, self.sr)
        # low-pass at f1 | all-pass at f1 | all-pass at f2 for the low band | low-pass at f2 | all-pass at f2
        return [lp1, lr4_allpass(lp1), lr4_allpass(lp2), lp2, lr4_allpass(lp2)]

    def retune(self, f1: float, f2: float) -> None:
        for flt, sos in zip(self._filters, self._designs(f1, f2)):
            flt.set_sos(sos)

    def reset(self) -> None:
        for flt in self._filters:
            flt.reset()

    def split(self, block: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lp1, ap1, low_ap2, lp2, high_ap2 = self._filters
        low1 = lp1.process(block)
        rest = ap1.process(block) - low1                  # = the f1 high-pass
        mid = lp2.process(rest)
        return low_ap2.process(low1), mid, high_ap2.process(rest) - mid
