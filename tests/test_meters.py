import numpy as np
import pytest

import math

from audora.loudness import _energy_cumsums
from audora.play.meters import StreamLoudness, spectrum_curve
from signals import fake_song, pink_noise, sine


def _feed(meter, samples, chunk):
    for i in range(0, len(samples), chunk):
        meter.process(samples[i:i + chunk])


def test_steady_sine_reads_its_loudness():
    x = sine(997, 4.0, dbfs=-20.0).samples
    m = StreamLoudness(44100, 2)
    _feed(m, x, 1024)
    assert abs(m.momentary_lufs + 20.0) < 0.2 and abs(m.short_term_lufs + 20.0) < 0.2


def test_short_term_is_the_plain_three_second_k_weighted_energy():
    """A short-term meter is ungated (EBU Tech 3341), unlike the gated integrated loudness."""
    x = fake_song(8.0, seed=7)
    m = StreamLoudness(44100, 2)
    _feed(m, x.samples, 1000)
    cs = _energy_cumsums(x)
    n = 3 * 44100
    expected = -0.691 + 10 * math.log10(((cs[-1] - cs[-1 - n]) / n).sum())
    assert abs(m.short_term_lufs - expected) < 0.01


def test_chunking_independent_and_mono():
    x = fake_song(5.0, seed=8).samples
    a, b = StreamLoudness(44100, 2), StreamLoudness(44100, 2)
    _feed(a, x, 128)
    _feed(b, x, 4096)
    assert a.momentary_lufs == pytest.approx(b.momentary_lufs, abs=1e-9)
    mono = StreamLoudness(44100, 1)
    _feed(mono, x[:, :1], 1024)
    assert np.isfinite(mono.momentary_lufs)


def test_silence_and_short_input_read_minus_inf_and_reset_forgets():
    m = StreamLoudness(44100, 2)
    _feed(m, sine(997, 0.2).samples, 1024)
    assert m.momentary_lufs == float("-inf") and m.short_term_lufs == float("-inf")
    quiet = StreamLoudness(44100, 2)
    _feed(quiet, np.zeros((5 * 44100, 2)), 1024)
    assert quiet.momentary_lufs == float("-inf") and quiet.short_term_lufs == float("-inf")
    loud = StreamLoudness(44100, 2)
    _feed(loud, sine(997, 4.0, dbfs=-20.0).samples, 1024)
    loud.reset()
    assert loud.momentary_lufs == float("-inf")


def test_spectrum_peaks_at_the_tone():
    x = sine(1000, 1.0, dbfs=-12.0).samples
    freqs, db = spectrum_curve(x, 44100)
    assert len(freqs) == len(db) == 96 and np.isfinite(db).all()
    assert abs(freqs[int(np.argmax(db))] - 1000) < 80
    assert freqs[0] == pytest.approx(20.0) and freqs[-1] <= 20000.0


def test_spectrum_of_pink_noise_slopes_about_minus_3_db_per_octave():
    x = pink_noise(8.0, dbfs=-20.0, seed=3).samples
    curves = [spectrum_curve(x[i:i + 4096], 44100)[1] for i in range(0, 20 * 4096, 4096)]
    freqs = spectrum_curve(x[:4096], 44100)[0]
    db = np.mean(curves, axis=0)
    sel = (freqs >= 100) & (freqs <= 10000)
    slope = np.polyfit(np.log2(freqs[sel]), db[sel], 1)[0]
    assert -4.5 <= slope <= -1.5


def test_spectrum_handles_short_and_mono_input_and_low_sample_rates():
    f, d = spectrum_curve(np.zeros((100, 1)), 44100)
    assert len(f) == 96 and np.isfinite(d).all()
    f32, d32 = spectrum_curve(pink_noise(1.0, sr=32000).samples, 32000)
    assert f32[-1] <= 0.45 * 32000 and np.isfinite(d32).all()
