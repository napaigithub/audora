"""EQ bands and the plan for them from an analysis. The filtering itself is `audora.stream.eq`."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from audora.analysis import BAND_CENTERS_HZ, Analysis

EQ_LIMIT_DB = 3.0
_KINDS = ("lowshelf",) + ("peaking",) * (len(BAND_CENTERS_HZ) - 2) + ("highshelf",)


@dataclass(frozen=True)
class EqBand:
    kind: str
    f0: float
    gain_db: float
    q: float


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
