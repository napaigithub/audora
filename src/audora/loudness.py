"""Loudness metering: ITU-R BS.1770-4 integrated LUFS, loudness range, true peak."""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.signal import firwin, resample_poly, sosfilt

from audora.audio import Audio

_ABS_GATE_LUFS = -70.0
_TP_CHUNK = 1 << 18          # frames per oversampling chunk (bounds memory on long files)
# the 4x anti-imaging filter `resample_poly(x, 4, 1)` would design itself on every call (this is its design)
_TP_WINDOW = firwin(2 * 10 * 4 + 1, 1.0 / 4, window=("kaiser", 5.0))
_TP_THREADS = max(1, min(4, os.cpu_count() or 1))
_TP_PAD = 512                # extra frames each side so chunk edges match the whole-signal result


def _k_weighting_sos(sr: int) -> np.ndarray:
    """K-weighting (shelf + high-pass) designed for any sample rate by bilinear transform."""
    # Stage 1: high-frequency shelf (+4 dB)
    f0, gain_db, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / sr)
    vh = 10 ** (gain_db / 20)
    vb = vh ** 0.4996667741545416
    a0 = 1 + k / q + k * k
    shelf = [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0,
             1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    # Stage 2: revised low-frequency (RLB) high-pass
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / sr)
    a0 = 1 + k / q + k * k
    hp = [1.0, -2.0, 1.0, 1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    return np.array([shelf, hp])


def _energy_cumsums(audio: Audio) -> np.ndarray:
    """Per-channel cumulative sum of squared K-weighted samples, shape (frames + 1, channels)."""
    y = sosfilt(_k_weighting_sos(audio.sr), audio.samples.astype(np.float64), axis=0)
    cs = np.zeros((y.shape[0] + 1, y.shape[1]))
    np.cumsum(y * y, axis=0, out=cs[1:])
    return cs


def _window_energies(cs: np.ndarray, win: int, hop: int) -> np.ndarray:
    """Sum over channels of mean-square energy for each window, shape (n_windows,)."""
    starts = np.arange(0, cs.shape[0] - 1 - win + 1, hop)
    z = (cs[starts + win] - cs[starts]) / win
    return z.sum(axis=1)


def _to_lufs(z: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return -0.691 + 10 * np.log10(z)


def integrated_lufs(audio: Audio) -> float:
    win = int(round(0.4 * audio.sr))
    hop = int(round(0.1 * audio.sr))
    if audio.frames < win:
        return float("-inf")
    z = _window_energies(_energy_cumsums(audio), win, hop)
    z = z[_to_lufs(z) > _ABS_GATE_LUFS]
    if z.size == 0:
        return float("-inf")
    rel_gate = _to_lufs(np.array([z.mean()]))[0] - 10.0
    z = z[_to_lufs(z) > rel_gate]
    if z.size == 0:
        return float("-inf")
    return float(_to_lufs(np.array([z.mean()]))[0])


def loudness_range_lu(audio: Audio) -> float:
    win = 3 * audio.sr
    hop = audio.sr
    if audio.frames < win:
        return 0.0
    z = _window_energies(_energy_cumsums(audio), win, hop)
    z = z[_to_lufs(z) > _ABS_GATE_LUFS]
    if z.size < 2:
        return 0.0
    rel_gate = _to_lufs(np.array([z.mean()]))[0] - 20.0
    values = _to_lufs(z)
    values = values[values > rel_gate]
    if values.size < 2:
        return 0.0
    return float(np.percentile(values, 95) - np.percentile(values, 10))


def _oversampled_chunks(x: np.ndarray):
    """Yield (start, end, |4x oversampled signal| for frames start..end) chunk by chunk (bounds memory)."""
    n = x.shape[0]
    for start in range(0, n, _TP_CHUNK):
        end = min(start + _TP_CHUNK, n)
        lo = max(0, start - _TP_PAD)
        hi = min(n, end + _TP_PAD)
        up = resample_poly(x[lo:hi].astype(np.float64), 4, 1, axis=0, window=_TP_WINDOW.copy())   # (scipy scales its filter in place)
        yield start, end, np.abs(up[4 * (start - lo): 4 * (end - lo)])


def true_peak_envelope(x: np.ndarray) -> np.ndarray:
    """Per original frame i: the largest |value| over all channels of the 4x-oversampled signal
    in [i, i+1). Shape (frames,). Processed in chunks to bound memory."""
    env = np.empty(x.shape[0])
    for start, end, mag in _oversampled_chunks(x):
        env[start:end] = np.maximum(mag.reshape(end - start, -1).max(axis=1), np.abs(x[start:end]).max(axis=1))
    return env


def _chunk_peak(x: np.ndarray, start: int) -> float:
    end = min(start + _TP_CHUNK, x.shape[0])
    lo, hi = max(0, start - _TP_PAD), min(x.shape[0], end + _TP_PAD)
    up = resample_poly(x[lo:hi].astype(np.float64), 4, 1, axis=0, window=_TP_WINDOW.copy())
    return float(np.abs(up[4 * (start - lo): 4 * (end - lo)]).max())


def true_peak_dbtp(audio: Audio) -> float:
    if audio.frames == 0:
        return float("-inf")
    x = audio.samples
    peak = float(np.abs(x).max())
    starts = range(0, x.shape[0], _TP_CHUNK)
    workers = min(_TP_THREADS, len(starts))
    if workers > 1:                       # the filtering releases the GIL: long files use every core
        with ThreadPoolExecutor(workers) as pool:
            peak = max([peak, *pool.map(lambda s: _chunk_peak(x, s), starts)])
    else:
        peak = max([peak, *(_chunk_peak(x, s) for s in starts)])
    return 20 * math.log10(peak) if peak > 0 else float("-inf")
