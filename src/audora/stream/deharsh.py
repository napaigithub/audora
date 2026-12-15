"""Streaming de-harsh (also used as the manual de-esser): cut a band only when it jumps above its
own recent level. Causal, so it can run on a live stream."""
from __future__ import annotations

import math

import numpy as np

from audora.stream.core import QUANTUM, Ramp
from audora.stream.crossover import StreamCrossover3

_HOP = 64                  # frames per level measurement
_TRIGGER_DB = 3.0          # act only above the normal level by more than this
_ATTACK_MS = 2.0
_RELEASE_MS = 50.0
_SLOW_RISE_S = 0.2         # the "normal level" follows louder material fairly quickly...
_SLOW_FALL_S = 1.0         # ...and forgets it slowly, so a burst is judged against what came before
_CUT_RAMP_S = 0.030


class StreamDeHarsh:
    latency = 0

    def __init__(self, sr: int, channels: int, band_hz: tuple[float, float] = (5000.0, 14000.0),
                 max_cut_db: float = 0.0) -> None:
        self.sr, self.channels = sr, channels
        lo, hi = self._clamp(*band_hz)
        self._xo = StreamCrossover3(sr, channels, lo, hi)
        ramp_frames = int(round(_CUT_RAMP_S * sr))
        self._lo, self._hi = Ramp(math.log(lo), ramp_frames), Ramp(math.log(hi), ramp_frames)   # in log-frequency
        self._max_cut = Ramp(max_cut_db, int(round(_CUT_RAMP_S * sr)))
        rate = sr / _HOP
        self._att = math.exp(-1.0 / (_ATTACK_MS * 1e-3 * rate))
        self._rel = math.exp(-1.0 / (_RELEASE_MS * 1e-3 * rate))
        self._rise = math.exp(-1.0 / (_SLOW_RISE_S * rate))
        self._fall = math.exp(-1.0 / (_SLOW_FALL_S * rate))
        self.reset()

    def _clamp(self, lo: float, hi: float) -> tuple[float, float]:
        hi = min(hi, 0.9 * self.sr / 2)
        return min(lo, 0.8 * hi), hi

    def set_max_cut_db(self, db: float) -> None:
        self._max_cut.set(max(0.0, db))

    def set_band(self, lo_hz: float, hi_hz: float) -> None:
        """Move the band; the crossover glides there over 30 ms (a jump of the filters makes clicks)."""
        lo, hi = self._clamp(lo_hz, hi_hz)
        self._lo.set(math.log(lo))
        self._hi.set(math.log(hi))

    def reset(self) -> None:
        self._xo.reset()
        self._slow: float | None = None      # the "normal" level of the band, set from the first hop
        self._g = 0.0                        # smoothed cut in dB at the end of the last hop
        self.current_cut_db = 0.0

    def _split(self, block: np.ndarray):
        """The three bands; while the band is gliding the crossover is retuned every hop."""
        if not (self._lo.active or self._hi.active):
            return self._xo.split(block)
        pieces = []
        for start in range(0, block.shape[0], _HOP):
            lo, hi = self._lo.take(_HOP)[-1], self._hi.take(_HOP)[-1]
            self._xo.retune(math.exp(lo), math.exp(hi))
            pieces.append(self._xo.split(block[start:start + _HOP]))
        return tuple(np.vstack([p[k] for p in pieces]) for k in range(3))

    def process(self, block: np.ndarray) -> np.ndarray:
        n = block.shape[0]
        assert n % QUANTUM == 0
        low, mid, high = self._split(block)
        nb = n // _HOP
        power = (mid * mid).sum(axis=1).reshape(nb, _HOP).mean(axis=1)
        max_cut = self._max_cut.take(n)[_HOP - 1::_HOP]
        slow, g = self._slow, self._g
        ends = np.empty(nb)
        for k, p in enumerate(power.tolist()):
            if slow is None:
                slow = p
            excess_db = 10.0 * math.log10((p + 1e-20) / (max(slow, 0.0) + 1e-20))
            target = min(max(excess_db - _TRIGGER_DB, 0.0), float(max_cut[k]))
            c = self._att if target > g else self._rel
            g = c * g + (1.0 - c) * target
            ends[k] = g
            a = self._rise if p > slow else self._fall
            slow = a * slow + (1.0 - a) * p
        starts = np.concatenate([[self._g], ends[:-1]])
        frac = (np.arange(_HOP) + 1) / _HOP
        cut = (starts[:, None] + (ends - starts)[:, None] * frac[None, :]).reshape(n)
        self._slow, self._g = slow, g
        self.current_cut_db = float(g)
        return low + (10.0 ** (-cut / 20.0))[:, None] * mid + high
