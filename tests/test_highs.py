import math

import numpy as np
import pytest

from audora.dsp.highs import HARSH_FLOOR_DB, HARSH_FULL_DB, scale_deharsh, tame_highs
from signals import make_analysis, music_then_silence, pink_noise, sine


def _band_energy_db(audio, lo, hi):
    spec = np.abs(np.fft.rfft(audio.samples[:, 0].astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(audio.frames, 1 / audio.sr)
    return 10 * math.log10(spec[(freqs >= lo) & (freqs < hi)].sum())


def _with_bursts(noise, freq=8000.0, amp=0.2, every=0.5, length=0.05):
    x = noise.samples.copy()
    sr = noise.sr
    n = int(length * sr)
    burst = amp * np.sin(2 * np.pi * freq * np.arange(n) / sr) * np.hanning(n)
    for t0 in np.arange(0.5, noise.duration_s - length, every):
        i = int(t0 * sr)
        x[i:i + n] += burst[:, None]
    return noise.replace(x)


def test_cuts_harsh_bursts_but_not_lows():
    noise = pink_noise(10.0, dbfs=-20.0, seed=8)
    tone = sine(200, 10.0, dbfs=-20.0)
    before = noise.replace(noise.samples + tone.samples)
    before = _with_bursts(before)
    after = tame_highs(before, max_cut_db=4.0)
    assert _band_energy_db(before, 5000, 14000) - _band_energy_db(after, 5000, 14000) >= 1.5
    assert abs(_band_energy_db(before, 150, 250) - _band_energy_db(after, 150, 250)) < 0.1


def test_clean_material_untouched():
    noise = pink_noise(10.0, dbfs=-20.0, seed=9)
    after = tame_highs(noise, max_cut_db=4.0)
    assert abs(_band_energy_db(noise, 5000, 14000) - _band_energy_db(after, 5000, 14000)) < 0.5


def test_zero_cut_is_identity():
    x = _with_bursts(pink_noise(5.0, seed=10))
    assert np.max(np.abs(tame_highs(x, max_cut_db=0.0).samples - x.samples)) < 1e-6


@pytest.mark.parametrize("channels,sr", [(1, 44100), (2, 32000), (2, 96000)])
def test_shape_and_sample_rate_preserved(channels, sr):
    x = _with_bursts(pink_noise(4.0, sr=sr, channels=channels, seed=11))
    y = tame_highs(x, max_cut_db=4.0)
    assert y.samples.shape == x.samples.shape and y.sr == sr
    assert np.isfinite(y.samples).all()


def test_scale_deharsh_mapping():
    mid = (HARSH_FLOOR_DB + HARSH_FULL_DB) / 2
    assert scale_deharsh(make_analysis(harshness_db=HARSH_FLOOR_DB - 2), 4.0) == 0.0
    assert scale_deharsh(make_analysis(harshness_db=HARSH_FULL_DB), 4.0) == 4.0
    assert scale_deharsh(make_analysis(harshness_db=HARSH_FULL_DB + 5), 4.0) == 4.0
    assert abs(scale_deharsh(make_analysis(harshness_db=mid), 4.0) - 2.0) < 1e-9


@pytest.mark.parametrize("seed", range(8))
def test_silence_after_music_stays_finite(seed):
    y = tame_highs(music_then_silence(seed), max_cut_db=4.0)
    assert np.isfinite(y.samples).all()
