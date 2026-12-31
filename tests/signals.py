"""Shared synthetic test signals. Test-only code; never imported by the app."""
from __future__ import annotations

import numpy as np

from audora.analysis import Analysis
from audora.audio import Audio


def make_analysis(**overrides) -> Analysis:
    """An Analysis with sensible defaults; override any field by keyword."""
    fields = dict(sr=44100, loudness_lufs=-14.0, lra_lu=5.0, true_peak_dbtp=-1.0,
                  crest_db=12.0, bandwidth_hz=None, band_db=(0.0,) * 7,
                  correlation=0.9, width_ratio=0.5, harshness_db=-14.0)
    fields.update(overrides)
    return Analysis(**fields)


def _amp(dbfs: float) -> float:
    return 10.0 ** (dbfs / 20.0)


def sine(freq: float, dur: float, sr: int = 44100, dbfs: float = -20.0,
         channels: int = 2, phase: float = 0.0) -> Audio:
    n = int(round(dur * sr))
    t = np.arange(n) / sr
    x = _amp(dbfs) * np.sin(2 * np.pi * freq * t + phase)
    return Audio(np.tile(x[:, None], (1, channels)).astype(np.float32), sr)


def _pink(n: int, rng: np.random.Generator) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    spec /= np.sqrt(f)
    spec[0] = 0.0
    return np.fft.irfft(spec, n)


def pink_noise(dur: float, sr: int = 44100, dbfs: float = -20.0,
               channels: int = 2, seed: int = 0) -> Audio:
    """Pink noise, independent per channel, normalised so the sample peak is dbfs."""
    rng = np.random.default_rng(seed)
    n = int(round(dur * sr))
    x = np.stack([_pink(n, rng) for _ in range(channels)], axis=1)
    x *= _amp(dbfs) / np.max(np.abs(x))
    return Audio(x.astype(np.float32), sr)


def fake_song(dur: float = 20.0, sr: int = 44100, seed: int = 0) -> Audio:
    """Stereo pink noise with slow swells plus a few sine notes; stands in for music."""
    rng = np.random.default_rng(seed)
    n = int(round(dur * sr))
    t = np.arange(n) / sr
    common = _pink(n, rng)
    chans = []
    for _ in range(2):
        noise = 0.7 * common + 0.5 * _pink(n, rng)
        swell = 0.65 + 0.35 * np.sin(2 * np.pi * 0.15 * t + rng.uniform(0, 6))
        notes = sum(a * np.sin(2 * np.pi * f * t) for f, a in
                    ((110.0, 0.5), (220.0, 0.35), (440.0, 0.25), (1760.0, 0.08)))
        chans.append(noise * swell + notes * (0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * t) ** 2))
    x = np.stack(chans, axis=1)
    x *= _amp(-3.0) / np.max(np.abs(x))
    return Audio(x.astype(np.float32), sr)


def music_then_silence(seed: int, dur: float = 12.0, tail: float = 2.0, sr: int = 44100) -> Audio:
    """Noise that fades out over its last third, followed by `tail` seconds of digital silence."""
    x = pink_noise(dur, sr=sr, dbfs=-10.0, seed=seed)
    samples = x.samples.copy()
    n = samples.shape[0]
    samples[2 * n // 3:] *= np.linspace(1.0, 0.0, n - 2 * n // 3)[:, None]
    return Audio(np.vstack([samples, np.zeros((int(tail * sr), samples.shape[1]), np.float32)]), sr)


def with_lufs(audio: Audio, lufs: float) -> Audio:
    """Scale audio by a plain gain so its integrated loudness is `lufs`."""
    from audora.loudness import integrated_lufs
    gain = 10.0 ** ((lufs - integrated_lufs(audio)) / 20.0)
    return audio.replace(audio.samples * np.float32(gain))


def brickwall_lowpass(audio: Audio, cutoff_hz: float) -> Audio:
    """Zero every FFT bin above cutoff_hz (mimics a lossy-codec cutoff)."""
    spec = np.fft.rfft(audio.samples.astype(np.float64), axis=0)
    freqs = np.fft.rfftfreq(audio.frames, 1.0 / audio.sr)
    spec[freqs > cutoff_hz] = 0.0
    y = np.fft.irfft(spec, audio.frames, axis=0)
    return audio.replace(y.astype(np.float32))
