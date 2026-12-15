"""Streaming stereo width and bass-to-mono, done in mid/side."""
from __future__ import annotations

import numpy as np

from audora.dsp.filters import lr4_sos
from audora.stream.core import QUANTUM, Ramp, StreamSOS
from audora.stream.crossover import lr4_allpass

_RAMP_S = 0.030


class StreamStereo:
    latency = 0

    def __init__(self, sr: int, channels: int, width: float = 1.0, mono_below_hz: float = 120.0) -> None:
        self.sr, self.channels = sr, channels
        self.mono_below_hz = mono_below_hz
        self._width = Ramp(width, int(round(_RAMP_S * sr)))
        if channels == 2 and mono_below_hz > 0:
            self._side_hp = StreamSOS(lr4_sos("highpass", mono_below_hz, sr), 1)
            # mid gets the matching all-pass (an LR4 low-pass + high-pass is exactly this one section)
            self._mid_ap = StreamSOS(lr4_allpass(lr4_sos("lowpass", mono_below_hz, sr)), 1)

    def set_width(self, width: float) -> None:
        self._width.set(width)

    def reset(self) -> None:
        if self.channels == 2 and self.mono_below_hz > 0:
            for f in (self._side_hp, self._mid_ap):
                f.reset()

    def process(self, block: np.ndarray) -> np.ndarray:
        n = block.shape[0]
        assert n % QUANTUM == 0
        if self.channels != 2:
            return block
        if self.mono_below_hz <= 0 and not self._width.active and self._width.value == 1.0:
            return block
        mid, side = (block[:, 0] + block[:, 1]) / 2, (block[:, 0] - block[:, 1]) / 2
        side = side * self._width.take(n)
        if self.mono_below_hz > 0:
            side = self._side_hp.process(side[:, None])[:, 0]
            # the high-pass shifts the side's phase; give mid the same shift (low + high = all-pass)
            mid = self._mid_ap.process(mid[:, None])[:, 0]
        return np.stack([mid + side, mid - side], axis=1)
