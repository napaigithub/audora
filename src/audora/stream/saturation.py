"""Streaming soft saturation at 2x oversampling. Amount 0 passes the (delayed) input through."""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import firwin

from audora.stream.core import QUANTUM, Ramp

_TAPS = 63                         # linear-phase FIR used for both the up and the down conversion
_RAMP_S = 0.030
_BLEND_AT = 0.1                    # drive at which the saturated path has fully replaced the dry one


class StreamSaturation:
    def __init__(self, sr: int, channels: int, amount: float = 0.0) -> None:
        self.sr, self.channels = sr, channels
        self._h = firwin(_TAPS, 0.5, window=("kaiser", 8.0))      # cut-off at the original Nyquist
        self.latency = (_TAPS - 1) // 2        # up (31 samples at 2x) + down (31 at 2x) = 31 frames
        # the filter split into its even and odd taps: zero-stuffing wastes half the multiplications
        he, ho = self._h[0::2], self._h[1::2]
        self._taps = {"up_even": 2.0 * he, "up_odd": 2.0 * ho, "down_even": he, "down_odd": ho}
        self._amount = Ramp(float(np.clip(amount, 0.0, 1.0)), int(round(_RAMP_S * sr)))
        self.reset()

    def set_amount(self, amount: float) -> None:
        self._amount.set(float(np.clip(amount, 0.0, 1.0)))

    def reset(self) -> None:
        self._zi = {k: np.zeros((len(t) - 1, self.channels)) for k, t in self._taps.items()}
        self._last_odd = np.zeros((1, self.channels))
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

    def _fir(self, name: str, x: np.ndarray) -> np.ndarray:
        taps = self._taps[name]
        joined = np.concatenate([self._zi[name], x])                # the previous inputs the filter still needs, then this block
        self._zi[name] = joined[len(x):]
        windows = sliding_window_view(joined, len(taps), axis=0)    # (frames, channels, taps); one matrix product
        return windows @ taps[::-1]

    def _wet(self, block: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Up to 2x (two phases), shape with tanh, back down to 1x: the polyphase form of
        zero-stuff -> filter -> shape -> filter -> drop every other sample."""
        d1 = d[:, None]
        safe = np.maximum(d1, 1e-9)
        active = d1 > 1e-9
        shape = lambda y: np.where(active, np.tanh(safe * y) / safe, y)
        z_even = shape(self._fir("up_even", block))
        z_odd = shape(self._fir("up_odd", block))
        delayed = np.vstack([self._last_odd, z_odd[:-1]])         # odd samples sit one 2x-sample earlier
        self._last_odd = z_odd[-1:]
        return self._fir("down_even", z_even) + self._fir("down_odd", delayed)
