import numpy as np
import pytest
from scipy.signal import sosfilt

from audora.dsp.filters import design_biquad
import audora.stream.core as core
from audora.stream.core import QUANTUM, Ramp, StreamSOS, run_stage


class Delay:
    """A stand-in stage that delays its input by n frames."""

    def __init__(self, n, channels):
        self.latency = n
        self._buf = np.zeros((n, channels))

    def process(self, block):
        both = np.vstack([self._buf, block])
        self._buf = both[-self.latency:]
        return both[:block.shape[0]]

    def reset(self):
        self._buf[:] = 0.0


def test_quantum_is_128():
    assert QUANTUM == 128


def test_ramp_is_linear_and_settles():
    r = Ramp(0.0, 100)
    r.set(1.0)
    assert r.take(50)[-1] == pytest.approx(0.5)
    assert r.take(50)[-1] == 1.0
    assert not r.active
    assert np.all(r.take(10) == 1.0)


def test_ramp_retargeted_mid_ramp_starts_from_the_current_value():
    r = Ramp(0.0, 100)
    r.set(1.0)
    r.take(50)
    r.set(0.0)
    first = r.take(1)[0]
    assert 0.4 < first < 0.5 and r.value == pytest.approx(first)
    assert r.take(200)[-1] == 0.0


def test_stream_sos_matches_whole_file_filtering():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((4096, 2))
    sos = design_biquad("peaking", 1000, 48000, 6.0, 1.0)
    expected = sosfilt(sos, x, axis=0)
    for chunk in (128, 256, 1024):
        f = StreamSOS(sos, 2)
        out = np.vstack([f.process(x[i:i + chunk]) for i in range(0, len(x), chunk)])
        assert np.max(np.abs(out - expected)) < 1e-12
    f = StreamSOS(sos, 2)
    first = f.process(x[:128])
    f.process(x[128:256])
    f.reset()
    assert np.array_equal(f.process(x[:128]), first)


def test_set_sos_keeps_the_state():
    sos_a = design_biquad("peaking", 1000, 48000, 0.0, 1.0)
    sos_b = design_biquad("peaking", 1000, 48000, 6.0, 1.0)
    f = StreamSOS(sos_a, 1)
    f.process(np.ones((128, 1)))
    f.set_sos(sos_b)
    assert np.isfinite(f.process(np.ones((128, 1)))).all()


def test_run_stage_trims_and_aligns_a_delaying_stage():
    x = np.random.default_rng(2).standard_normal((1000, 2))
    out = run_stage(Delay(5, 2), x)
    assert out.shape == x.shape
    assert np.max(np.abs(out - x)) < 1e-12


def test_run_stage_rejects_unaligned_chunk():
    with pytest.raises(ValueError):
        run_stage(Delay(0, 1), np.zeros((256, 1)), chunk=100)


def test_the_direct_kernel_and_the_public_function_agree(monkeypatch):
    rng = np.random.default_rng(3)
    x = rng.standard_normal((2048, 2))
    sos = np.vstack([design_biquad("peaking", 1000, 48000, 6.0, 1.0), design_biquad("highpass", 80, 48000)])
    fast = run_stage(StreamSOS(sos, 2), x)
    monkeypatch.setattr(core, "_KERNEL", None)
    slow = run_stage(StreamSOS(sos, 2), x)
    assert np.max(np.abs(fast - slow)) < 1e-12


def test_the_kernel_self_check_trusts_the_real_one_and_rejects_bad_ones():
    """Review finding: a future SciPy could keep the private function but change what it does."""
    assert core._KERNEL is None or core._check_kernel(core._KERNEL)
    assert not core._check_kernel(lambda sos, x, zi: None)                    # does nothing: output is wrong
    def broken(sos, x, zi):
        raise ValueError("signature changed")
    assert not core._check_kernel(broken)
    def scaled(sos, x, zi):
        x *= 1.001                                                           # runs, but gives the wrong numbers
    assert not core._check_kernel(scaled)
