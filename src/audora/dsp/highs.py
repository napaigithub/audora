"""Dynamic de-harsh / de-ess: cut the 5-14 kHz band only when it jumps above its own average."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt

from audora.analysis import Analysis
from audora.audio import Audio

HARSH_FLOOR_DB = -18.0      # starting values, tune by ear: no cut at/below this harshness
HARSH_FULL_DB = -10.0       # full cut at/above this harshness

_HOP_MS = 2.0               # the level detector works on blocks this long
_SLOW_S = 1.0               # "normal" level = average over this window
_TRIGGER_DB = 3.0           # act only when a block exceeds the normal level by more than this
_ATTACK_MS = 2.0
_RELEASE_MS = 50.0


def scale_deharsh(analysis: Analysis, max_cut_db: float) -> float:
    """0 at/below HARSH_FLOOR_DB, max_cut_db at/above HARSH_FULL_DB, linear between."""
    frac = (analysis.harshness_db - HARSH_FLOOR_DB) / (HARSH_FULL_DB - HARSH_FLOOR_DB)
    return float(max_cut_db * min(max(frac, 0.0), 1.0))


def tame_highs(audio: Audio, max_cut_db: float,
               band_hz: tuple[float, float] = (5000.0, 14000.0)) -> Audio:
    if max_cut_db <= 0:
        return audio
    sr = audio.sr
    lo, hi = band_hz[0], min(band_hz[1], 0.9 * sr / 2)
    x = audio.samples.astype(np.float64)
    n = x.shape[0]

    # zero-phase band so that "x minus part of the band" really lowers the band's level
    band = sosfiltfilt(butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos"), x, axis=0)

    hop = max(1, int(round(_HOP_MS * 1e-3 * sr)))
    nb = -(-n // hop)
    power = np.pad((band ** 2).sum(axis=1), (0, nb * hop - n)).reshape(nb, hop).mean(axis=1)
    slow = uniform_filter1d(power, size=max(1, int(round(_SLOW_S * 1e3 / _HOP_MS))), mode="nearest")
    slow = np.maximum(slow, 0.0)        # the running sum can leave tiny negatives after loud passages
    excess_db = 10 * np.log10((power + 1e-20) / (slow + 1e-20))
    target = np.clip(excess_db - _TRIGGER_DB, 0.0, max_cut_db)

    att = math.exp(-_HOP_MS / _ATTACK_MS)
    rel = math.exp(-_HOP_MS / _RELEASE_MS)
    cut = np.empty(nb)
    g = 0.0
    for i, t in enumerate(target.tolist()):
        c = att if t > g else rel
        g = c * g + (1.0 - c) * t
        cut[i] = g

    centers = np.arange(nb) * hop + hop / 2
    gain = 10.0 ** (-np.interp(np.arange(n), centers, cut) / 20.0)
    out = x - (1.0 - gain)[:, None] * band
    return audio.replace(out.astype(np.float32))
