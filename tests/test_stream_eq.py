import math

import numpy as np
import pytest

from scipy.signal import sosfilt

from audora.dsp.eq import EqBand, plan_eq
from audora.dsp.filters import design_biquad
from audora.stream.core import run_stage
from audora.stream.eq import StreamEQ
from signals import make_analysis, pink_noise, sine

TARGET = (3.0, 3.0, 1.0, 0.0, -1.0, -3.0, -6.0)


def _bands():
    return plan_eq(make_analysis(band_db=(0, 0, 0, 0, -10, -20, -30)), TARGET, 1.0)


def _feed(stage, x, chunk=128):
    return np.vstack([stage.process(x[i:i + chunk]) for i in range(0, len(x), chunk)])


def _reference(x, bands, sr, highpass_hz=25.0):
    """The textbook version: every section designed directly and run over the whole signal at once."""
    rows = [design_biquad("highpass", highpass_hz, sr)]
    rows += [design_biquad(b.kind, b.f0, sr, b.gain_db, b.q) for b in bands if b.f0 < 0.45 * sr]
    return sosfilt(np.vstack(rows), x, axis=0)


def test_matches_whole_file_filtering():
    x = pink_noise(5.0, seed=1)
    bands = _bands()
    out = run_stage(StreamEQ(44100, 2, bands), x.samples)
    assert np.max(np.abs(out - _reference(x.samples.astype(np.float64), bands, 44100))) < 1e-9


def test_chunking_independent():
    x = pink_noise(3.0, seed=2).samples
    a = run_stage(StreamEQ(44100, 2, _bands()), x, chunk=128)
    b = run_stage(StreamEQ(44100, 2, _bands()), x, chunk=4096)
    assert np.max(np.abs(a - b)) < 1e-9


def test_zero_gains_leave_only_the_highpass():
    x = pink_noise(3.0, seed=3).samples.astype(np.float64)
    flat = [EqBand(b.kind, b.f0, 0.0, b.q) for b in _bands()]
    out = run_stage(StreamEQ(44100, 2, flat), x)
    expected = sosfilt(design_biquad("highpass", 25.0, 44100), x, axis=0)
    assert np.max(np.abs(out - expected)) < 1e-9


def test_gain_change_ramps_without_a_click():
    sr = 48000
    x = sine(1000, 2.0, sr=sr, dbfs=-20.0).samples.astype(np.float64)
    eq = StreamEQ(sr, 2, [EqBand("peaking", 1000, 0.0, 1.0)])
    pieces = []
    for i in range(0, len(x), 128):
        if i == 48000 // 128 * 128:
            eq.set_gains([6.0])
        pieces.append(eq.process(x[i:i + 128]))
    y = np.vstack(pieces)[:, 0]
    change = 48000 // 128 * 128
    jump = lambda a: np.max(np.abs(np.diff(a)))
    ten_ms = int(0.010 * sr)
    assert jump(y[change:change + ten_ms]) <= 1.5 * jump(y[change - ten_ms:change])


def test_ramp_reaches_the_target():
    sr = 48000
    x = sine(1000, 1.0, sr=sr, dbfs=-20.0).samples.astype(np.float64)
    eq = StreamEQ(sr, 2, [EqBand("peaking", 1000, 0.0, 1.0)])
    eq.set_gains([6.0])
    y = _feed(eq, x)
    rms = lambda a: 20 * math.log10(np.sqrt(np.mean(a[int(0.3 * sr):] ** 2)))
    assert abs(rms(y) - rms(x) - 6.0) < 0.2
    assert eq.gains() == (6.0,)


@pytest.mark.parametrize("sr,channels", [(32000, 2), (96000, 2), (44100, 1)])
def test_other_sample_rates_and_mono(sr, channels):
    x = pink_noise(2.0, sr=sr, channels=channels).samples
    out = run_stage(StreamEQ(sr, channels, _bands()), x)
    assert out.shape == x.shape and np.isfinite(out).all()
