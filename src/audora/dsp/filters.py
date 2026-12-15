"""Biquad filter design (RBJ audio-EQ cookbook) and application."""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import butter, sosfilt

from audora.audio import Audio

_KINDS = ("highpass", "lowshelf", "highshelf", "peaking")


def lr4_sos(kind: str, fc: float, sr: int) -> np.ndarray:
    """Linkwitz-Riley 4th-order low/high-pass: two cascaded 2nd-order Butterworths."""
    sos = butter(2, fc, btype=kind, fs=sr, output="sos")
    return np.vstack([sos, sos])


def design_biquad(kind: str, f0: float, sr: int, gain_db: float = 0.0, q: float = 0.707) -> np.ndarray:
    """One second-order section, shape (1, 6), normalised so a0 == 1."""
    if kind not in _KINDS:
        raise ValueError(f"Unknown filter kind {kind!r}; expected one of {_KINDS}")
    a = 10 ** (gain_db / 40)
    w0 = 2 * math.pi * f0 / sr
    cosw, alpha = math.cos(w0), math.sin(w0) / (2 * q)
    if kind == "peaking":
        b = [1 + alpha * a, -2 * cosw, 1 - alpha * a]
        den = [1 + alpha / a, -2 * cosw, 1 - alpha / a]
    elif kind == "highpass":
        b = [(1 + cosw) / 2, -(1 + cosw), (1 + cosw) / 2]
        den = [1 + alpha, -2 * cosw, 1 - alpha]
    else:
        s = 2 * math.sqrt(a) * alpha
        if kind == "lowshelf":
            b = [a * ((a + 1) - (a - 1) * cosw + s),
                 2 * a * ((a - 1) - (a + 1) * cosw),
                 a * ((a + 1) - (a - 1) * cosw - s)]
            den = [(a + 1) + (a - 1) * cosw + s,
                   -2 * ((a - 1) + (a + 1) * cosw),
                   (a + 1) + (a - 1) * cosw - s]
        else:
            b = [a * ((a + 1) + (a - 1) * cosw + s),
                 -2 * a * ((a - 1) + (a + 1) * cosw),
                 a * ((a + 1) + (a - 1) * cosw - s)]
            den = [(a + 1) - (a - 1) * cosw + s,
                   2 * ((a - 1) - (a + 1) * cosw),
                   (a + 1) - (a - 1) * cosw - s]
    return np.array([[b[0] / den[0], b[1] / den[0], b[2] / den[0], 1.0, den[1] / den[0], den[2] / den[0]]])


def apply_sos(audio: Audio, sos: np.ndarray) -> Audio:
    y = sosfilt(sos, audio.samples.astype(np.float64), axis=0)
    return audio.replace(y.astype(np.float32))
