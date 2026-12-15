import math

import numpy as np
import pytest

from audora.audio import Audio
from audora.dsp.saturation import saturate
from audora.dsp.stereo import adjust_stereo
from signals import pink_noise, sine


def _rms_db(a):
    return 20 * math.log10(np.sqrt(np.mean(a.samples.astype(np.float64) ** 2)))


def _bin_db(a, freq):
    spec = np.abs(np.fft.rfft(a.samples[:, 0].astype(np.float64)))
    return 20 * math.log10(spec[int(round(freq * a.frames / a.sr))])


def _side_mid_db(a, lo):
    """Side-to-mid energy ratio in dB for content above `lo` Hz."""
    freqs = np.fft.rfftfreq(a.frames, 1 / a.sr)
    left, right = (np.fft.rfft(a.samples[:, c].astype(np.float64)) for c in (0, 1))
    mid, side = (left + right) / 2, (left - right) / 2
    sel = freqs > lo
    return 10 * math.log10(np.sum(np.abs(side[sel]) ** 2) / np.sum(np.abs(mid[sel]) ** 2))


def test_saturate_zero_is_identity():
    x = pink_noise(1.0, dbfs=-6.0)
    assert np.max(np.abs(saturate(x, 0.0).samples - x.samples)) < 1e-6


def test_saturate_adds_harmonics_without_level_jump():
    x = sine(1000, 1.0, dbfs=-12.0)
    y = saturate(x, 0.5)
    assert _bin_db(y, 3000) - _bin_db(y, 1000) > -60.0
    assert abs(_rms_db(y) - _rms_db(x)) < 0.5
    assert y.samples.shape == x.samples.shape


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_saturate_rejects_amount_outside_0_to_1(bad):
    with pytest.raises(ValueError):
        saturate(sine(1000, 0.5), bad)


def test_width_one_no_bass_mono_is_identity():
    x = pink_noise(1.0, seed=12)
    y = adjust_stereo(x, width=1.0, mono_below_hz=0.0)
    assert np.max(np.abs(y.samples - x.samples)) < 1e-5


def test_bass_made_mono():
    left = sine(60, 3.0, channels=1).samples
    x = Audio(np.hstack([left, -left]), 44100)          # all side energy, at 60 Hz
    y = adjust_stereo(x, width=1.0)
    side = lambda a: np.sqrt(np.mean(((a.samples[:, 0] - a.samples[:, 1]) / 2)[44100:] ** 2))
    assert 20 * math.log10(side(x) / side(y)) >= 20.0


def test_width_scales_side_above_the_bass_region():
    x = pink_noise(10.0, seed=13)
    y = adjust_stereo(x, width=1.2)
    # measured above 1 kHz, where the bass-mono filter is flat
    assert abs((_side_mid_db(y, 1000) - _side_mid_db(x, 1000)) - 1.58) < 0.3


def test_mono_input_unchanged_by_both():
    x = sine(440, 1.0, channels=1)
    assert np.array_equal(adjust_stereo(x, width=1.3).samples, x.samples)
    assert saturate(x, 0.0).samples.shape == (x.frames, 1)
    assert saturate(x, 0.5).samples.shape == (x.frames, 1)


@pytest.mark.parametrize("freq,max_leak_db", [(300, -25.0), (1000, -40.0)])
def test_panned_instruments_keep_their_side(freq, max_leak_db):
    left = sine(freq, 2.0, channels=1).samples
    x = Audio(np.hstack([left, np.zeros_like(left)]), 44100)             # hard left
    y = adjust_stereo(x, width=1.0)
    rms = lambda a: np.sqrt(np.mean(a[44100:].astype(np.float64) ** 2))
    leak_db = 20 * math.log10(rms(y.samples[:, 1]) / rms(y.samples[:, 0]))
    assert leak_db < max_leak_db
