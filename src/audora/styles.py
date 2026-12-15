"""The three mastering styles and the loudness target presets.

All numbers are starting values, meant to be tuned by ear on real Suno tracks.
`target_db` is a relative tonal curve over `audora.analysis.BAND_CENTERS_HZ`.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Style:
    name: str
    target_db: tuple[float, ...]
    eq_strength: float
    comp_ratio: float
    saturation: float
    width: float
    max_deharsh_db: float


STYLES: dict[str, Style] = {
    "warm": Style("warm", (4, 4, 2, 0, -2, -5, -9), 0.5, 1.6, 0.35, 1.00, 4.0),
    "balanced": Style("balanced", (3, 3, 1, 0, -1, -3, -6), 0.5, 1.8, 0.25, 1.05, 3.5),
    "open": Style("open", (2, 2, 0, 0, 0, -2, -4), 0.5, 2.0, 0.15, 1.10, 3.0),
}

TARGETS: dict[str, float] = {"streaming": -14.0, "louder": -11.0, "loud": -9.0}
