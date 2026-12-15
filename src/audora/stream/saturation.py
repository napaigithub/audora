"""Streaming soft saturation at 2x oversampling. Amount 0 passes the (delayed) input through."""
from __future__ import annotations

import numpy as np
from scipy.signal import firwin, lfilter

from audora.stream.core import QUANTUM, Ramp

_TAPS = 63                         # linear-phase FIR used for both the up and the down conversion
_RAMP_S = 0.030
_BLEND_AT = 0.1                    # drive at which the saturated path has fully replaced the dry one


class StreamSaturation:
    def __init__(self, sr: int, channels: int, amount: float = 0.0) -> None:
        self.sr, self.channels = sr, channels
        self._h = firwin(_TAPS, 0.5, window=("kaiser", 8.0))      # cut-off at the original Nyquist
        self.latency = (_TAPS - 1) // 2        # up (31 samples at 2x) + down (31 at 2x) = 31 frames
        self._amount = Ramp(float(np.clip(amount, 0.0, 1.0)), int(round(_RAMP_S * sr)))
        self.reset()

    def set_amount(self, amount: float) -> None:
        self._amount.set(float(np.clip(amount, 0.0, 1.0)))

    def reset(self) -> None:
        self._zi_up = np.zeros((_TAPS - 1, self.channels))
        self._zi_down = np.zeros((_TAPS - 1, self.channels))
        self._dry = np.zeros((self.latency, self.channels))

    def process(self, block: np.ndarray) -> np.ndarray:
        n = block.shape[0]
        assert n % QUANTUM == 0
        both = np.vstack([self._dry, block])                # the dry path, delayed to line up
        dry = both[:n]
        self._dry = both[n:]
        d = 3.0 * self._amount.take(n)
        mix = np.clip(d / _BLEND_AT, 0.0, 1.0)
        if not mix.any():
            self._advance_oversampler(block)                # keep the filter state valid for later
            return dry
        wet = self._wet(block, d)
        return (1.0 - mix)[:, None] * dry + mix[:, None] * wet

    def _advance_oversampler(self, block: np.ndarray) -> None:
        self._wet(block, np.zeros(block.shape[0]))

    def _wet(self, block: np.ndarray, d: np.ndarray) -> np.ndarray:
        n = block.shape[0]
        up = np.zeros((2 * n, self.channels))
        up[::2] = block
        up, self._zi_up = lfilter(2.0 * self._h, [1.0], up, axis=0, zi=self._zi_up)
        d2 = np.repeat(d, 2)[:, None]
        safe = np.maximum(d2, 1e-9)
        shaped = np.where(d2 > 1e-9, np.tanh(safe * up) / safe, up)
        down, self._zi_down = lfilter(self._h, [1.0], shaped, axis=0, zi=self._zi_down)
        return down[::2]
