import math

import numpy as np
import pytest
from scipy.signal import resample_poly

import audora.loudness as loudness
from audora.audio import Audio
from audora.loudness import integrated_lufs, loudness_range_lu, true_peak_dbtp
from signals import pink_noise, sine


@pytest.mark.parametrize("sr", [44100, 48000, 96000])
def test_stereo_sine_minus20_reads_minus20_lufs(sr):
    x = sine(997, 10.0, sr=sr, dbfs=-20.0)
    assert abs(integrated_lufs(x) + 20.0) < 0.1


def test_mono_sine_reads_3_lu_lower():
    x = sine(997, 10.0, dbfs=-20.0, channels=1)
    assert abs(integrated_lufs(x) + 23.01) < 0.1


def test_silence_and_short_return_minus_inf():
    silent = Audio(np.zeros((5 * 44100, 2), dtype=np.float32), 44100)
    short = sine(997, 0.2)
    assert integrated_lufs(silent) == float("-inf")
    assert integrated_lufs(short) == float("-inf")


def test_true_peak_sees_intersample_peak():
    x = sine(12000, 1.0, sr=48000, dbfs=0.0, phase=math.pi / 4)
    # An abrupt start rings when reconstructed (a real overshoot, not meter error), so fade the edges.
    fade = np.ones(x.frames)
    ramp = np.hanning(4800)[:2400]
    fade[:2400], fade[-2400:] = ramp, ramp[::-1]
    x = x.replace(x.samples * fade[:, None])
    sample_peak_db = 20 * math.log10(np.max(np.abs(x.samples)))
    assert abs(sample_peak_db + 3.01) < 0.1
    assert abs(true_peak_dbtp(x) - 0.0) < 0.1


def test_true_peak_of_silence_is_minus_inf():
    silent = Audio(np.zeros((1000, 2), dtype=np.float32), 44100)
    assert true_peak_dbtp(silent) == float("-inf")


def test_true_peak_chunking_matches_whole_signal(monkeypatch):
    x = pink_noise(3.0, sr=48000, dbfs=-6.0, seed=3)
    whole = resample_poly(x.samples.astype(np.float64), 4, 1, axis=0)
    expected = 20 * math.log10(np.max(np.abs(whole)))
    monkeypatch.setattr(loudness, "_TP_CHUNK", 4096)
    assert abs(true_peak_dbtp(x) - expected) < 0.01


def test_lra_flat_vs_stepped():
    flat = pink_noise(30.0, dbfs=-30.0, seed=1)
    assert loudness_range_lu(flat) < 1.0
    stepped = flat.samples.copy()
    stepped[stepped.shape[0] // 2:] *= 10 ** (10 / 20)
    lra = loudness_range_lu(flat.replace(stepped))
    assert 8.0 < lra < 12.0


def test_true_peak_detector_designs_its_filter_once(monkeypatch):
    """The limiter asks for the true-peak envelope of every block: a new FIR design per call was ~8% of the chain."""
    import audora.loudness as L
    import scipy.signal._signaltools as st
    calls = []
    real = st.firwin
    monkeypatch.setattr(st, "firwin", lambda *a, **k: calls.append(1) or real(*a, **k))
    x = np.random.default_rng(0).standard_normal((4096, 2)) * 0.1
    for _ in range(5):
        L.true_peak_envelope(x)
    assert not calls


def test_true_peak_of_a_long_file_matches_the_chunk_by_chunk_result():
    """Long files are measured on several threads; the answer must not depend on how that is split up."""
    rng = np.random.default_rng(3)
    x = (rng.standard_normal((loudness._TP_CHUNK * 3 + 777, 2)) * 0.1).astype(np.float32)
    x[loudness._TP_CHUNK * 2 + 5, 1] = 0.9                               # the peak sits in the third chunk
    expected = max(float(np.abs(x).max()), *(float(m.max()) for _, _, m in loudness._oversampled_chunks(x)))
    assert loudness.true_peak_dbtp(Audio(x, 48000)) == pytest.approx(20 * math.log10(expected), abs=1e-9)
