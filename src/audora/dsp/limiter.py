"""True-peak limiter: look-ahead gain curve from a 4x-oversampled peak detector."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter1d

from audora.audio import Audio
from audora.loudness import true_peak_dbtp, true_peak_envelope

_BLOCK = 16                  # release recursion runs on blocks of this many frames


def limit_true_peak(audio: Audio, ceiling_dbtp: float = -1.0, lookahead_ms: float = 5.0,
                    release_ms: float = 80.0) -> tuple[Audio, float]:
    """Return (limited audio, maximum gain reduction in dB >= 0). Same length, zero latency."""
    x = audio.samples.astype(np.float64)
    n = x.shape[0]
    ceiling = 10.0 ** (ceiling_dbtp / 20.0)

    env = true_peak_envelope(audio.samples)
    env = np.maximum(env, np.concatenate([[0.0], env[:-1]]))        # protect both sides of each frame
    needed = np.minimum(1.0, ceiling / np.maximum(env, 1e-12))
    if needed.min() >= 1.0:
        return audio, 0.0

    # attack: min over +-L frames then a box average of the same width never exceeds `needed`
    width = 2 * int(round(lookahead_ms * 1e-3 * audio.sr)) + 1
    gain = uniform_filter1d(minimum_filter1d(needed, width, mode="nearest"), width, mode="nearest")

    # release: gain may recover only slowly (exponential), run per block
    nb = -(-n // _BLOCK)
    block_min = np.pad(gain, (0, nb * _BLOCK - n), constant_values=1.0).reshape(nb, _BLOCK).min(axis=1)
    rel = math.exp(-1.0 / (release_ms * 1e-3 * audio.sr / _BLOCK))
    held = np.empty(nb)
    g = 1.0
    for i, b in enumerate(block_min.tolist()):
        g = min(b, 1.0 - (1.0 - g) * rel)
        held[i] = g
    centers = np.arange(nb) * _BLOCK + _BLOCK / 2
    gain = np.minimum(np.interp(np.arange(n), centers, held), gain)

    out = audio.replace((x * gain[:, None]).astype(np.float32))

    # safety pass: the gain curve is smooth, so any residual overshoot is tiny; trim it exactly
    overshoot = true_peak_dbtp(out) - ceiling_dbtp
    trim = 0.0
    if overshoot > 0:
        trim = overshoot + 1e-4
        out = out.replace(out.samples * np.float32(10.0 ** (-trim / 20.0)))
    return out, float(-20.0 * math.log10(gain.min()) + trim)
