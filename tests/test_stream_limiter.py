import math

import numpy as np
import pytest

from audora.audio import Audio
from audora.loudness import true_peak_dbtp
from audora.stream.core import run_stage
from audora.stream.limiter import StreamLimiter
from signals import pink_noise, sine


def _tp(samples, sr):
    return true_peak_dbtp(Audio(np.asarray(samples, dtype=np.float32), sr))


def _limit(x, sr=44100, chunk=1024, **kw):
    lim = StreamLimiter(sr, x.shape[1], **kw)
    return run_stage(lim, x, chunk=chunk), lim


def test_never_exceeds_the_ceiling_on_loud_noise():
    x = pink_noise(5.0, dbfs=3.0, seed=14).samples.astype(np.float64)
    out, _ = _limit(x)
    assert _tp(out, 44100) <= -1.0 + 0.01


def test_intersample_peak_handled():
    x = sine(12000, 2.0, sr=48000, dbfs=0.0, phase=math.pi / 4).samples.astype(np.float64) * 2.0
    assert _tp(x, 48000) > 5.0
    out, _ = _limit(x, sr=48000)
    assert _tp(out, 48000) <= -1.0 + 0.01


def test_custom_ceiling_respected():
    x = pink_noise(3.0, dbfs=-2.0, seed=15).samples.astype(np.float64)
    out, _ = _limit(x, ceiling_dbtp=-3.0)
    assert _tp(out, 44100) <= -3.0 + 0.01


def test_below_ceiling_untouched():
    x = sine(1000, 2.0, dbfs=-10.0).samples.astype(np.float64)
    out, lim = _limit(x)
    assert np.max(np.abs(out - x)) < 1e-4 and lim.max_gain_reduction_db < 0.01


def test_reports_gain_reduction_and_can_reset_it():
    x = sine(1000, 3.0, dbfs=5.0).samples.astype(np.float64)
    _, lim = _limit(x)
    assert 5.5 <= lim.max_gain_reduction_db <= 8.0
    lim.reset_stats()
    assert lim.max_gain_reduction_db == 0.0


def test_gain_recovers_after_a_transient():
    x = sine(1000, 4.0, dbfs=-20.0).samples.astype(np.float64)
    y = x.copy()
    y[44100:44105] += 1.5
    out, lim = _limit(y)
    assert lim.max_gain_reduction_db > 3.0
    assert np.max(np.abs(out[3 * 44100:] - x[3 * 44100:])) < 1e-3
    assert np.max(np.abs(out[:43000] - x[:43000])) < 1e-6


def test_over_full_scale_input_is_finite_and_safe():
    x = pink_noise(3.0, dbfs=12.0, seed=17).samples.astype(np.float64)
    assert np.max(np.abs(x)) > 3.5
    out, _ = _limit(x)
    assert np.isfinite(out).all() and _tp(out, 44100) <= -1.0 + 0.01


def test_latency_value():
    for sr in (32000, 44100, 48000, 96000):
        lim = StreamLimiter(sr, 2)
        half = 8 * round(0.005 * sr / 8)
        assert lim.latency == 2 * half and lim.latency % 16 == 0


def test_chunking_independent_mono_and_silence():
    x = pink_noise(3.0, dbfs=3.0, seed=18, channels=1).samples.astype(np.float64)
    a, _ = _limit(x, chunk=128)
    b, _ = _limit(x, chunk=4096)
    assert np.max(np.abs(a - b)) < 1e-9 and a.shape == x.shape
    silent = np.zeros((44100, 2))
    out, lim = _limit(silent)
    assert np.array_equal(out, silent) and lim.max_gain_reduction_db == 0.0
