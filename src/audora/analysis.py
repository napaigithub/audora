"""Measure a track before any processing."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import welch

from audora.audio import Audio
from audora.loudness import integrated_lufs, loudness_range_lu
from audora.loudness import true_peak_dbtp as _true_peak_dbtp

BAND_CENTERS_HZ = (60, 150, 400, 1000, 2500, 6000, 12000)

_TINY = 1e-20
_CLIFF_DROP_DB = 35.0        # a lossy cutoff falls at least this far within _CLIFF_SPAN_HZ
_CLIFF_SPAN_HZ = 500.0
_CLIFF_BIN_HZ = 100.0
_BAND_FLOOR_DB = 60.0        # quietest band is clamped this far under the loudest before mean removal


@dataclass(frozen=True)
class Analysis:
    sr: int
    loudness_lufs: float
    lra_lu: float
    true_peak_dbtp: float
    crest_db: float                  # sample peak dBFS minus RMS dBFS (all channels)
    bandwidth_hz: float | None       # None = full bandwidth; else detected lossy cutoff
    band_db: tuple[float, ...]       # one per BAND_CENTERS_HZ, octave-band energy, mean removed
    correlation: float               # L/R correlation, -1..1; 1.0 for mono
    width_ratio: float               # side RMS / mid RMS; 0.0 for mono
    harshness_db: float              # 5-14 kHz energy minus 150-5000 Hz energy, dB


def _db(power: float) -> float:
    return 10 * math.log10(max(power, _TINY))


def _band_power(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> float:
    sel = (freqs >= lo) & (freqs < hi)
    if not sel.any():
        return 0.0
    return float(np.sum(psd[sel]) * (freqs[1] - freqs[0]))


def _detect_bandwidth(freqs: np.ndarray, psd: np.ndarray, sr: int) -> float | None:
    """Find a hard high-frequency cutoff (as left by lossy encoders), or None."""
    nyq = sr / 2
    edges = np.arange(0.0, nyq, _CLIFF_BIN_HZ)
    centers = edges + _CLIFF_BIN_HZ / 2
    level = np.array([10 * math.log10(max(_band_power(freqs, psd, e, e + _CLIFF_BIN_HZ), _TINY))
                      for e in edges])
    ref_sel = (centers >= 8000) & (centers < 10000)
    if not ref_sel.any():
        return None
    ref = 10 * math.log10(max(np.mean(10 ** (level[ref_sel] / 10)), _TINY))
    span = int(_CLIFF_SPAN_HZ / _CLIFF_BIN_HZ)
    last = int((0.95 * nyq) / _CLIFF_BIN_HZ)
    for i in range(int(10000 / _CLIFF_BIN_HZ), min(last, len(level) - span)):
        if level[i] < ref - 20.0:          # not part of the music any more
            continue
        if level[i] - level[i + span] >= _CLIFF_DROP_DB:
            for j in range(i, i + span + 1):
                if level[j] < level[i] - _CLIFF_DROP_DB / 2:
                    cutoff = float(centers[j])
                    return cutoff if cutoff < 0.95 * nyq else None
    return None


def analyze(audio: Audio, true_peak_dbtp: float | None = None) -> Analysis:
    """`true_peak_dbtp` may be given when the caller has already measured it (it is the slowest measurement)."""
    lufs = integrated_lufs(audio)
    if lufs == float("-inf"):
        raise ValueError("Track too short or silent")
    x = audio.samples.astype(np.float64)
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x * x)))
    crest = 20 * math.log10(peak / rms)

    if audio.channels == 2:
        left, right = x[:, 0], x[:, 1]
        denom = math.sqrt(float(np.sum(left * left) * np.sum(right * right)))
        correlation = float(np.sum(left * right) / denom) if denom > 0 else 1.0
        mid, side = (left + right) / 2, (left - right) / 2
        width = float(np.sqrt(np.mean(side * side)) / max(np.sqrt(np.mean(mid * mid)), 1e-12))
        mono = mid
    else:
        correlation, width, mono = 1.0, 0.0, x[:, 0]

    freqs, psd = welch(mono, fs=audio.sr, nperseg=8192)
    nyq = audio.sr / 2
    raw = [_db(_band_power(freqs, psd, c / math.sqrt(2), min(c * math.sqrt(2), nyq)))
           for c in BAND_CENTERS_HZ]
    raw = [max(v, max(raw) - _BAND_FLOOR_DB) for v in raw]
    mean = sum(raw) / len(raw)
    band_db = tuple(v - mean for v in raw)

    harshness = (_db(_band_power(freqs, psd, 5000, min(14000, nyq)))
                 - _db(_band_power(freqs, psd, 150, 5000)))

    return Analysis(
        sr=audio.sr,
        loudness_lufs=lufs,
        lra_lu=loudness_range_lu(audio),
        true_peak_dbtp=_true_peak_dbtp(audio) if true_peak_dbtp is None else true_peak_dbtp,
        crest_db=crest,
        bandwidth_hz=_detect_bandwidth(freqs, psd, audio.sr),
        band_db=band_db,
        correlation=correlation,
        width_ratio=width,
        harshness_db=harshness,
    )
