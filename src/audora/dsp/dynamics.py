"""Feed-forward compressor and a 3-band compressor with Linkwitz-Riley crossovers."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.signal import butter, sosfilt

from audora.analysis import Analysis
from audora.audio import Audio

BACKOFF_CREST_DB = 9.0           # crest below this = "already limited": ratios forced to 1.0
CROSSOVERS_HZ = (200.0, 3000.0)

_BLOCK = 32                      # detector works on blocks of this many frames
_THRESHOLD_OFFSET_DB = 3.0       # planned threshold sits this far above the band's RMS level
_BAND_FLOOR_DB = -90.0
_TIMES_MS = ((30.0, 200.0), (15.0, 150.0), (5.0, 100.0))    # (attack, release) for low, mid, high


@dataclass(frozen=True)
class BandComp:
    threshold_db: float
    ratio: float
    attack_ms: float
    release_ms: float
    makeup_db: float = 0.0


def _gain_db(x: np.ndarray, sr: int, comp: BandComp) -> np.ndarray:
    """Per-frame gain in dB (<= makeup): linked peak detector, smoothed attack/release."""
    n = x.shape[0]
    if comp.ratio <= 1.0:
        return np.full(n, comp.makeup_db)
    nb = -(-n // _BLOCK)
    peak = np.pad(np.abs(x).max(axis=1), (0, nb * _BLOCK - n)).reshape(nb, _BLOCK).max(axis=1)
    # look across neighbouring blocks (~2 ms) so low-pitched peaks are never missed
    padded = np.pad(peak, 1, mode="edge")
    peak = np.maximum(np.maximum(padded[:-2], padded[1:-1]), padded[2:])
    level_db = 20 * np.log10(np.maximum(peak, 1e-9))
    target = np.maximum(level_db - comp.threshold_db, 0.0) * (1.0 - 1.0 / comp.ratio)

    rate = sr / _BLOCK
    att = math.exp(-1.0 / (comp.attack_ms * 1e-3 * rate))
    rel = math.exp(-1.0 / (comp.release_ms * 1e-3 * rate))
    reduction = np.empty(nb)
    g = 0.0
    for i, t in enumerate(target.tolist()):
        c = att if t > g else rel
        g = c * g + (1.0 - c) * t
        reduction[i] = g
    centers = np.arange(nb) * _BLOCK + _BLOCK / 2
    return comp.makeup_db - np.interp(np.arange(n), centers, reduction)


def _compress64(x: np.ndarray, sr: int, comp: BandComp) -> np.ndarray:
    return x * (10.0 ** (_gain_db(x, sr, comp) / 20.0))[:, None]


def compress(audio: Audio, comp: BandComp) -> Audio:
    y = _compress64(audio.samples.astype(np.float64), audio.sr, comp)
    return audio.replace(y.astype(np.float32))


def _lr4(kind: str, fc: float, sr: int) -> np.ndarray:
    sos = butter(2, fc, btype=kind, fs=sr, output="sos")
    return np.vstack([sos, sos])          # two cascaded 2nd-order Butterworths = Linkwitz-Riley 4


def _split(x: np.ndarray, sr: int, crossovers: tuple[float, float]) -> list[np.ndarray]:
    """Low / mid / high bands that sum back to an all-pass copy of x."""
    f1, f2 = crossovers
    low = sosfilt(_lr4("lowpass", f1, sr), x, axis=0)
    rest = sosfilt(_lr4("highpass", f1, sr), x, axis=0)
    # the low band also passes the f2 crossover (as lp + hp) so all three bands share its phase
    low = sosfilt(_lr4("lowpass", f2, sr), low, axis=0) + sosfilt(_lr4("highpass", f2, sr), low, axis=0)
    return [low, sosfilt(_lr4("lowpass", f2, sr), rest, axis=0), sosfilt(_lr4("highpass", f2, sr), rest, axis=0)]


def multiband_compress(audio: Audio, crossovers_hz: tuple[float, float],
                       bands: Sequence[BandComp]) -> Audio:
    if len(bands) != 3:
        raise ValueError("multiband_compress needs exactly 3 band settings")
    parts = _split(audio.samples.astype(np.float64), audio.sr, crossovers_hz)
    out = sum(_compress64(p, audio.sr, comp) for p, comp in zip(parts, bands))
    return audio.replace(out.astype(np.float32))


def plan_compression(audio: Audio, analysis: Analysis, style) -> list[BandComp]:
    """Three bands; thresholds sit just above each band's own level; ratio 1.0 if already squashed."""
    ratio = 1.0 if analysis.crest_db < BACKOFF_CREST_DB else float(style.comp_ratio)
    parts = _split(audio.samples.astype(np.float64), audio.sr, CROSSOVERS_HZ)
    plan = []
    for part, (attack, release) in zip(parts, _TIMES_MS):
        rms = math.sqrt(float(np.mean(part * part)))
        rms_db = max(20 * math.log10(rms) if rms > 0 else _BAND_FLOOR_DB, _BAND_FLOOR_DB)
        plan.append(BandComp(rms_db + _THRESHOLD_OFFSET_DB, ratio, attack, release, 0.0))
    return plan
