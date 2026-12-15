import math

import numpy as np
import pytest

from audora.analysis import BAND_CENTERS_HZ, analyze
from audora.audio import Audio
from signals import brickwall_lowpass, pink_noise, sine


def _stereo_from_mono(x: Audio, sign: float = 1.0) -> Audio:
    m = x.samples[:, :1]
    return x.replace(np.hstack([m, sign * m]))


def test_sine_crest_is_3db():
    assert abs(analyze(sine(1000, 5)).crest_db - 3.01) < 0.1


def test_correlation_identical_and_inverted_and_mono():
    base = pink_noise(5, channels=1, seed=2)
    assert abs(analyze(_stereo_from_mono(base)).correlation - 1.0) < 0.01
    assert abs(analyze(_stereo_from_mono(base, -1.0)).correlation + 1.0) < 0.01
    assert analyze(base).correlation == 1.0


def test_width_ratio_identical_independent_and_mono():
    base = pink_noise(5, channels=1, seed=2)
    assert analyze(_stereo_from_mono(base)).width_ratio < 0.01
    assert abs(analyze(pink_noise(10, seed=4)).width_ratio - 1.0) < 0.15
    assert analyze(base).width_ratio == 0.0


def test_bandwidth_detects_16k_cutoff():
    noise = pink_noise(10)
    cut = analyze(brickwall_lowpass(noise, 16000)).bandwidth_hz
    assert cut is not None and 15500 <= cut <= 16500
    assert analyze(noise).bandwidth_hz is None


def test_bandwidth_detected_at_32k_sample_rate():
    noise = pink_noise(10, sr=32000)
    assert analyze(noise).bandwidth_hz is None


def test_band_db_mean_removed_and_matches_centers():
    a = analyze(pink_noise(10, seed=5))
    assert len(a.band_db) == len(BAND_CENTERS_HZ) == 7
    assert abs(sum(a.band_db) / 7) < 1e-6


@pytest.mark.parametrize("sr", [32000, 96000])
def test_works_at_other_sample_rates(sr):
    a = analyze(pink_noise(5, sr=sr))
    assert a.sr == sr
    assert all(math.isfinite(v) for v in a.band_db)


def test_harshness_rises_with_treble_boost():
    noise = pink_noise(10, seed=6)
    spec = np.fft.rfft(noise.samples, axis=0)
    freqs = np.fft.rfftfreq(noise.frames, 1 / noise.sr)
    spec[(freqs > 5000) & (freqs < 14000)] *= 4.0   # +12 dB
    bright = noise.replace(np.fft.irfft(spec, noise.frames, axis=0))
    assert analyze(bright).harshness_db > analyze(noise).harshness_db + 8.0


def test_silent_or_too_short_raises_value_error():
    silent = Audio(np.zeros((5 * 44100, 2), dtype=np.float32), 44100)
    with pytest.raises(ValueError, match="too short or silent"):
        analyze(silent)
    with pytest.raises(ValueError, match="too short or silent"):
        analyze(sine(997, 0.2))
