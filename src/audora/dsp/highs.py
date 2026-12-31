"""How strongly to de-harsh a track, from its measured harshness.

The de-harsh stage itself is `audora.stream.deharsh`."""
from __future__ import annotations

from audora.analysis import Analysis

HARSH_FLOOR_DB = -18.0      # starting values, tune by ear: no cut at/below this harshness
HARSH_FULL_DB = -10.0       # full cut at/above this harshness


def scale_deharsh(analysis: Analysis, max_cut_db: float) -> float:
    """0 at/below HARSH_FLOOR_DB, max_cut_db at/above HARSH_FULL_DB, linear between."""
    frac = (analysis.harshness_db - HARSH_FLOOR_DB) / (HARSH_FULL_DB - HARSH_FLOOR_DB)
    return float(max_cut_db * min(max(frac, 0.0), 1.0))
