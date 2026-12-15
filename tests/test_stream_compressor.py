import math

import numpy as np
import pytest

from audora.dsp import dynamics
from audora.dsp.dynamics import BandComp
from audora.stream.compressor import StreamCompressor
from audora.stream.core import run_stage
from audora.stream.crossover import StreamCrossover3
from signals import pink_noise, sine


def _split_all(x, f1=200.0, f2=3000.0, sr=44100, chunk=128):
    xo = StreamCrossover3(sr, x.shape[1], f1, f2)
    parts = [xo.split(x[i:i + chunk]) for i in range(0, len(x), chunk)]
    return [np.vstack([p[k] for p in parts]) for k in range(3)]


def _db(a):
    return 20 * math.log10(np.sqrt(np.mean(np.asarray(a, dtype=np.float64) ** 2)))


def test_split_matches_the_offline_split():
    x = pink_noise(3.0, dbfs=-6.0, seed=4).samples.astype(np.float64)
    x = x[: len(x) // 128 * 128]
    expected = dynamics._split(x, 44100, (200.0, 3000.0))
    for got, want in zip(_split_all(x), expected):
        assert np.max(np.abs(got - want)) < 1e-9


def test_bands_sum_to_an_allpass():
    x = pink_noise(3.0, dbfs=-6.0, seed=5).samples.astype(np.float64)
    x = x[: len(x) // 128 * 128]
    low, mid, high = _split_all(x)
    assert abs(_db(low + mid + high) - _db(x)) < 0.1


def test_retune_keeps_the_filters_running():
    x = pink_noise(2.0, dbfs=-6.0, seed=6).samples.astype(np.float64)
    x = x[: len(x) // 128 * 128]
    xo = StreamCrossover3(44100, 2, 200.0, 3000.0)
    xo.split(x[:128])
    xo.retune(300.0, 5000.0)
    low, mid, high = xo.split(x[128:256])
    assert all(np.isfinite(b).all() for b in (low, mid, high))


def test_static_compression_curve():
    x = sine(1000, 3.0, dbfs=-10.0).samples
    y = run_stage(StreamCompressor(44100, 2, BandComp(-20.0, 4.0, 5.0, 100.0)), x)
    assert abs(20 * math.log10(np.max(np.abs(y[2 * 44100:]))) + 17.5) < 0.3


def test_below_threshold_untouched():
    x = sine(1000, 3.0, dbfs=-30.0).samples
    y = run_stage(StreamCompressor(44100, 2, BandComp(-20.0, 4.0, 5.0, 100.0)), x)
    assert np.max(np.abs(y - x)) < 1e-4


def test_makeup_gain_is_applied():
    x = sine(1000, 2.0, dbfs=-30.0).samples
    y = run_stage(StreamCompressor(44100, 2, BandComp(-20.0, 4.0, 5.0, 100.0, makeup_db=6.0)), x)
    assert abs(_db(y[44100:]) - _db(x[44100:]) - 6.0) < 0.1


def test_set_params_ramps_the_makeup():
    x = sine(1000, 2.0, dbfs=-30.0).samples.astype(np.float64)
    c = StreamCompressor(44100, 2, BandComp(-20.0, 4.0, 5.0, 100.0))
    first = np.vstack([c.process(x[i:i + 128]) for i in range(0, 44160 // 128 * 128, 128)])
    c.set_params(BandComp(-20.0, 4.0, 5.0, 100.0, makeup_db=6.0))
    second = np.vstack([c.process(x[i:i + 128]) for i in range(44160 // 128 * 128, 88064, 128)])
    jump = lambda a: np.max(np.abs(np.diff(a[:, 0])))
    assert jump(second[:441]) <= 1.5 * jump(first[-441:])
    assert abs(_db(second[-8820:]) - _db(x[-8820:]) - 6.0) < 0.2


def test_chunking_independent():
    x = pink_noise(3.0, dbfs=-6.0, seed=7).samples
    comp = BandComp(-25.0, 3.0, 10.0, 100.0)
    a = run_stage(StreamCompressor(44100, 2, comp), x, chunk=128)
    b = run_stage(StreamCompressor(44100, 2, comp), x, chunk=4096)
    assert np.max(np.abs(a - b)) < 1e-9


@pytest.mark.parametrize("channels", [1, 2])
def test_mono_and_stereo_shapes(channels):
    x = pink_noise(2.0, channels=channels, dbfs=-6.0).samples
    y = run_stage(StreamCompressor(44100, channels, BandComp(-25.0, 3.0, 10.0, 100.0)), x)
    assert y.shape == x.shape and np.isfinite(y).all()
    assert StreamCompressor(44100, channels, BandComp(-25.0, 3.0, 10.0, 100.0)).last_gain_db == 0.0
