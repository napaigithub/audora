import math

import numpy as np
import pytest
from scipy.signal import correlate

from audora.audio import Audio
from audora.dsp.limiter import limit_true_peak
from audora.loudness import true_peak_dbtp
from signals import pink_noise, sine


def test_never_exceeds_ceiling_on_loud_noise():
    x = pink_noise(5.0, dbfs=3.0, seed=14)                  # float samples above full scale
    out, _ = limit_true_peak(x)
    assert true_peak_dbtp(out) <= -1.0 + 0.01


def test_intersample_peak_handled():
    x = sine(12000, 2.0, sr=48000, dbfs=0.0, phase=math.pi / 4)
    x = x.replace(x.samples * 2.0)                          # true peak about +6 dBTP
    assert true_peak_dbtp(x) > 5.0
    out, _ = limit_true_peak(x)
    assert true_peak_dbtp(out) <= -1.0 + 0.01


def test_custom_ceiling_respected():
    out, _ = limit_true_peak(pink_noise(3.0, dbfs=-2.0, seed=15), ceiling_dbtp=-3.0)
    assert true_peak_dbtp(out) <= -3.0 + 0.01


def test_below_ceiling_untouched():
    x = sine(1000, 2.0, dbfs=-10.0)
    out, reduction = limit_true_peak(x)
    assert np.max(np.abs(out.samples - x.samples)) < 1e-4
    assert reduction < 0.01


def test_no_latency_same_length():
    x = pink_noise(3.0, dbfs=3.0, seed=16)
    out, _ = limit_true_peak(x)
    assert out.frames == x.frames and out.sr == x.sr
    xc = correlate(out.samples[:, 0].astype(np.float64), x.samples[:, 0].astype(np.float64),
                   mode="full", method="fft")
    assert int(np.argmax(xc)) - (x.frames - 1) == 0


def test_output_finite_for_over_full_scale():
    x = pink_noise(3.0, dbfs=6.0, seed=17)                  # peaks near +-2.0
    assert np.max(np.abs(x.samples)) > 1.9
    out, _ = limit_true_peak(x)
    assert np.isfinite(out.samples).all()


def test_reports_gain_reduction():
    x = sine(1000, 3.0, dbfs=5.0)                           # 6 dB over the -1 dBTP ceiling
    _, reduction = limit_true_peak(x)
    assert 5.5 <= reduction <= 8.0


def test_gain_recovers_after_a_transient():
    x = sine(1000, 4.0, dbfs=-20.0)
    samples = x.samples.copy()
    samples[44100:44105] += 1.5                             # one loud click at t = 1 s
    out, reduction = limit_true_peak(x.replace(samples))
    assert reduction > 3.0
    assert np.max(np.abs(out.samples[3 * 44100:] - x.samples[3 * 44100:])) < 1e-3      # fully recovered
    assert np.max(np.abs(out.samples[:43000] - x.samples[:43000])) < 1e-6              # nothing before the lookahead


def test_mono_input_supported():
    x = pink_noise(2.0, dbfs=3.0, channels=1, seed=18)
    out, _ = limit_true_peak(x)
    assert out.samples.shape == x.samples.shape
    assert true_peak_dbtp(out) <= -1.0 + 0.01


def test_silence_passes_through():
    silent = Audio(np.zeros((44100, 2), dtype=np.float32), 44100)
    out, reduction = limit_true_peak(silent)
    assert np.array_equal(out.samples, silent.samples) and reduction == 0.0
