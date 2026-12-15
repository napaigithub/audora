"""Stereo width and bass-to-mono, done in mid/side."""
from __future__ import annotations

import numpy as np
from scipy.signal import sosfilt

from audora.audio import Audio
from audora.dsp.filters import lr4_sos


def adjust_stereo(audio: Audio, width: float, mono_below_hz: float = 120.0) -> Audio:
    """Scale the side signal by `width` and remove side content below `mono_below_hz`."""
    if audio.channels == 1 or (width == 1.0 and mono_below_hz <= 0):
        return audio
    x = audio.samples.astype(np.float64)
    mid, side = (x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2
    side = side * width
    if mono_below_hz > 0:
        side = sosfilt(lr4_sos("highpass", mono_below_hz, audio.sr), side)
    return audio.replace(np.stack([mid + side, mid - side], axis=1).astype(np.float32))
