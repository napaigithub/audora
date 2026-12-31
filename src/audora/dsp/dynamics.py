"""Planning for the 3-band compressor (thresholds, times) and the offline band split it measures with.

The compressing itself is done by `audora.stream.compressor`."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import sosfilt

from audora.analysis import Analysis
from audora.audio import Audio
from audora.dsp.filters import lr4_sos

BACKOFF_CREST_DB = 9.0           # crest below this = "already limited": ratios forced to 1.0
CROSSOVERS_HZ = (200.0, 3000.0)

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


def _split(x: np.ndarray, sr: int, crossovers: tuple[float, float]) -> list[np.ndarray]:
    """Low / mid / high bands that sum back to an all-pass copy of x."""
    f1, f2 = crossovers
    low = sosfilt(lr4_sos("lowpass", f1, sr), x, axis=0)
    rest = sosfilt(lr4_sos("highpass", f1, sr), x, axis=0)
    # the low band also passes the f2 crossover (as lp + hp) so all three bands share its phase
    low = sosfilt(lr4_sos("lowpass", f2, sr), low, axis=0) + sosfilt(lr4_sos("highpass", f2, sr), low, axis=0)
    return [low, sosfilt(lr4_sos("lowpass", f2, sr), rest, axis=0), sosfilt(lr4_sos("highpass", f2, sr), rest, axis=0)]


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
