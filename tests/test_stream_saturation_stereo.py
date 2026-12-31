import math

import numpy as np
import pytest
from scipy.signal import firwin, lfilter

from audora.stream.core import run_stage
from audora.stream.saturation import StreamSaturation
from audora.stream.stereo import StreamStereo
from signals import pink_noise, sine


def _rms_db(a):
    return 20 * math.log10(np.sqrt(np.mean(np.asarray(a, dtype=np.float64) ** 2)))


def _bin_db(x, sr, freq):
    spec = np.abs(np.fft.rfft(np.asarray(x, dtype=np.float64)[:, 0]))
    return 20 * math.log10(spec[int(round(freq * len(x) / sr))])


def _side_mid_db(x, sr, lo):
    freqs = np.fft.rfftfreq(len(x), 1 / sr)
    left, right = (np.fft.rfft(x[:, c]) for c in (0, 1))
    mid, side = (left + right) / 2, (left - right) / 2
    sel = freqs > lo
    return 10 * math.log10(np.sum(np.abs(side[sel]) ** 2) / np.sum(np.abs(mid[sel]) ** 2))


def test_saturation_zero_is_the_delayed_input():
    x = pink_noise(2.0, dbfs=-6.0, seed=1).samples.astype(np.float64)
    y = run_stage(StreamSaturation(44100, 2, amount=0.0), x)
    assert np.max(np.abs(y - x)) < 1e-9


def test_saturation_adds_harmonics_without_a_level_jump():
    x = sine(1000, 2.0, dbfs=-12.0).samples.astype(np.float64)
    y = run_stage(StreamSaturation(44100, 2, amount=0.5), x)
    seg_x, seg_y = x[44100:], y[44100:]
    assert _bin_db(seg_y, 44100, 3000) - _bin_db(seg_y, 44100, 1000) > -60.0
    assert abs(_rms_db(seg_y) - _rms_db(seg_x)) < 1.0


def test_saturation_amount_change_ramps_without_a_click():
    x = sine(1000, 2.0, dbfs=-12.0).samples.astype(np.float64)
    s = StreamSaturation(44100, 2, amount=0.0)
    cut = 44100 // 128 * 128
    first = np.vstack([s.process(x[i:i + 128]) for i in range(0, cut, 128)])
    s.set_amount(1.0)
    second = np.vstack([s.process(x[i:i + 128]) for i in range(cut, 2 * cut, 128)])
    jump = lambda a: np.max(np.abs(np.diff(a[:, 0])))
    assert jump(second) <= 1.5 * jump(first)


def test_saturation_latency_is_constant_and_chunking_independent():
    x = pink_noise(2.0, dbfs=-6.0, seed=2).samples.astype(np.float64)
    a = run_stage(StreamSaturation(44100, 2, amount=0.6), x, chunk=128)
    b = run_stage(StreamSaturation(44100, 2, amount=0.6), x, chunk=4096)
    assert StreamSaturation(44100, 2).latency == 31 and np.max(np.abs(a - b)) < 1e-9


def test_width_one_and_no_bass_mono_is_identity():
    x = pink_noise(2.0, seed=3).samples.astype(np.float64)
    y = run_stage(StreamStereo(44100, 2, width=1.0, mono_below_hz=0.0), x)
    assert np.max(np.abs(y - x)) < 1e-5


def test_bass_made_mono():
    left = sine(60, 3.0, channels=1).samples.astype(np.float64)
    x = np.hstack([left, -left])
    y = run_stage(StreamStereo(44100, 2, width=1.0), x)
    side = lambda a: np.sqrt(np.mean(((a[:, 0] - a[:, 1]) / 2)[44100:] ** 2))
    assert 20 * math.log10(side(x) / side(y)) >= 20.0


@pytest.mark.parametrize("freq,max_leak_db", [(300, -25.0), (1000, -40.0)])
def test_panned_instruments_keep_their_side(freq, max_leak_db):
    left = sine(freq, 2.0, channels=1).samples.astype(np.float64)
    x = np.hstack([left, np.zeros_like(left)])
    y = run_stage(StreamStereo(44100, 2, width=1.0), x)
    rms = lambda a: np.sqrt(np.mean(a[44100:] ** 2))
    assert 20 * math.log10(rms(y[:, 1]) / rms(y[:, 0])) < max_leak_db


def test_width_scales_side_above_one_khz():
    x = pink_noise(10.0, seed=4).samples.astype(np.float64)
    y = run_stage(StreamStereo(44100, 2, width=1.2), x)
    assert abs((_side_mid_db(y, 44100, 1000) - _side_mid_db(x, 44100, 1000)) - 1.58) < 0.3


def test_width_change_ramps_without_a_click():
    sr = 44100
    left = sine(1000, 2.0, dbfs=-12.0, channels=1).samples.astype(np.float64)
    x = np.hstack([left, np.zeros_like(left)])                      # hard left: width changes the level of both sides
    st = StreamStereo(sr, 2, width=1.0, mono_below_hz=0.0)
    cut = sr // 128 * 128
    first = np.vstack([st.process(x[i:i + 128]) for i in range(0, cut, 128)])
    st.set_width(2.0)
    second = np.vstack([st.process(x[i:i + 128]) for i in range(cut, 2 * cut, 128)])
    jump = lambda a: np.max(np.abs(np.diff(a, axis=0)))
    ten_ms = int(0.010 * sr)
    assert jump(second[:ten_ms]) <= 1.5 * jump(first[-ten_ms:])


def test_mono_input_unchanged_by_stereo_and_chunking_independent():
    x = sine(440, 1.0, channels=1).samples.astype(np.float64)
    assert np.array_equal(run_stage(StreamStereo(44100, 1, width=1.3), x), x)
    n = pink_noise(2.0, seed=6).samples.astype(np.float64)
    a = run_stage(StreamStereo(44100, 2, width=1.4), n, chunk=128)
    b = run_stage(StreamStereo(44100, 2, width=1.4), n, chunk=4096)
    assert np.max(np.abs(a - b)) < 1e-9


def test_saturation_matches_the_direct_form_zero_stuffing_filter():
    """The fast two-phase implementation must equal the textbook zero-stuff, filter, shape, filter, drop."""
    amount, sr = 0.5, 44100
    x = pink_noise(1.0, dbfs=-12.0, seed=9).samples.astype(np.float64)
    n = len(x) // 128 * 128
    x = x[:n]
    h = firwin(63, 0.5, window=("kaiser", 8.0))
    up = np.zeros((2 * n, 2))
    up[::2] = x
    y = lfilter(2.0 * h, [1.0], up, axis=0)
    d = 3.0 * amount
    w = lfilter(h, [1.0], np.tanh(d * y) / d, axis=0)[::2]
    got = run_stage(StreamSaturation(sr, 2, amount=amount), x)
    assert np.max(np.abs(got[200:n - 31] - w[231:n])) < 1e-9      # stage output j is the filtered signal at j + 31
