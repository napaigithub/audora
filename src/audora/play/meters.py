"""Live meters: momentary and short-term loudness, and a smoothed spectrum curve for the display."""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from audora.loudness import _k_weighting_sos
from audora.stream.core import StreamSOS

_HOP_S = 0.1                 # loudness is accumulated in 100 ms steps
_MOMENTARY_HOPS = 4          # 400 ms
_SHORT_TERM_HOPS = 30        # 3 s


def _lufs(energies) -> float:
    mean = float(np.mean(energies))
    return -0.691 + 10.0 * math.log10(mean) if mean > 0 else float("-inf")


class StreamLoudness:
    """BS.1770 K-weighted loudness of a stream, as it plays."""

    def __init__(self, sr: int, channels: int) -> None:
        self._hop = max(1, int(round(_HOP_S * sr)))
        self._k = StreamSOS(_k_weighting_sos(sr), channels)
        self.reset()

    def reset(self) -> None:
        self._k.reset()
        self._hops: deque[float] = deque(maxlen=_SHORT_TERM_HOPS)
        self._acc, self._count = 0.0, 0

    def process(self, block: np.ndarray) -> None:
        y = self._k.process(np.asarray(block, dtype=np.float64))
        energy = (y * y).sum(axis=1)                       # all channels, per frame
        i, n = 0, energy.shape[0]
        while i < n:
            take = min(self._hop - self._count, n - i)
            self._acc += float(energy[i:i + take].sum())
            self._count += take
            i += take
            if self._count == self._hop:
                self._hops.append(self._acc / self._hop)
                self._acc, self._count = 0.0, 0

    @property
    def momentary_lufs(self) -> float:
        if len(self._hops) < _MOMENTARY_HOPS:
            return float("-inf")
        return _lufs(list(self._hops)[-_MOMENTARY_HOPS:])

    @property
    def short_term_lufs(self) -> float:
        if len(self._hops) < _SHORT_TERM_HOPS:
            return float("-inf")
        return _lufs(self._hops)


def spectrum_curve(samples: np.ndarray, sr: int, points: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """(frequencies, dB): the last 4096 frames of the mono mix, Hann-windowed, smoothed over 1/6 octave
    and sampled at log-spaced frequencies from 20 Hz up to 20 kHz (or 0.45 * sr)."""
    x = np.asarray(samples, dtype=np.float64)
    mono = x.mean(axis=1) if x.ndim == 2 else x
    frame = np.zeros(4096)
    tail = mono[-4096:]
    frame[4096 - len(tail):] = tail
    window = np.hanning(4096)
    power = (np.abs(np.fft.rfft(frame * window)) / (window.sum() / 2.0)) ** 2     # a full-scale sine reads 0 dB
    bins = np.fft.rfftfreq(4096, 1.0 / sr)
    freqs = np.geomspace(20.0, min(20000.0, 0.45 * sr), points)
    half = 2.0 ** (1.0 / 12.0)
    out = np.empty(points)
    for k, f in enumerate(freqs):
        sel = (bins >= f / half) & (bins <= f * half)
        out[k] = power[sel].mean() if sel.any() else np.interp(f, bins, power)
    return freqs, 10.0 * np.log10(out + 1e-20)
