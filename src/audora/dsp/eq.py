"""EQ: apply a list of bands, and plan one from an analysis."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from audora.analysis import BAND_CENTERS_HZ, Analysis
from audora.audio import Audio
from audora.dsp.filters import apply_sos, design_biquad

EQ_LIMIT_DB = 3.0
_KINDS = ("lowshelf",) + ("peaking",) * (len(BAND_CENTERS_HZ) - 2) + ("highshelf",)


@dataclass(frozen=True)
class EqBand:
    kind: str
    f0: float
    gain_db: float
    q: float


def apply_bands(audio: Audio, bands: Sequence[EqBand]) -> Audio:
    rows = [design_biquad(b.kind, b.f0, audio.sr, b.gain_db, b.q)
            for b in bands if b.gain_db != 0.0 and b.f0 < 0.45 * audio.sr]
    if not rows:
        return audio
    return apply_sos(audio, np.vstack(rows))


def plan_eq(analysis: Analysis, target_db: tuple[float, ...], strength: float = 0.5) -> list[EqBand]:
    """Move each band toward the target by `strength` of the gap, never more than +-EQ_LIMIT_DB."""
    measured = np.asarray(analysis.band_db, dtype=np.float64)
    target = np.asarray(target_db, dtype=np.float64)
    gap = (target - target.mean()) - (measured - measured.mean())
    gains = np.clip(gap * strength, -EQ_LIMIT_DB, EQ_LIMIT_DB)
    bands = []
    for kind, f0, gain in zip(_KINDS, BAND_CENTERS_HZ, gains):
        if analysis.bandwidth_hz is not None and f0 >= 0.9 * analysis.bandwidth_hz:
            gain = 0.0          # nothing real up there to boost or cut
        bands.append(EqBand(kind, float(f0), float(gain), 0.707 if kind != "peaking" else 1.0))
    return bands


def highpass_dc(audio: Audio, f0: float = 25.0) -> Audio:
    return apply_sos(audio, design_biquad("highpass", f0, audio.sr))
