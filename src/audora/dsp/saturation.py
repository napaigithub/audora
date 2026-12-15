"""Soft saturation: adds gentle harmonics, keeps the overall level."""
from __future__ import annotations

import numpy as np
from scipy.signal import resample_poly

from audora.audio import Audio


def saturate(audio: Audio, amount: float) -> Audio:
    """tanh waveshaper at 2x oversampling, level-matched (RMS) to the input. amount in 0..1."""
    if not 0.0 <= amount <= 1.0:
        raise ValueError("saturation amount must be between 0 and 1")
    if amount == 0.0:
        return audio
    drive = 1.0 + 3.0 * amount
    x = audio.samples.astype(np.float64)
    up = resample_poly(x, 2, 1, axis=0)
    shaped = resample_poly(np.tanh(drive * up) / np.tanh(drive), 1, 2, axis=0)
    rms_in, rms_out = np.sqrt(np.mean(x * x)), np.sqrt(np.mean(shaped * shaped))
    if rms_out > 0:
        shaped *= rms_in / rms_out
    return audio.replace(shaped.astype(np.float32))
