import math

import numpy as np
import pytest

from audora.stream.core import run_stage
from audora.stream.deharsh import StreamDeHarsh
from signals import music_then_silence, pink_noise, sine


def _band_energy_db(x, sr, lo, hi):
    spec = np.abs(np.fft.rfft(np.asarray(x, dtype=np.float64)[:, 0])) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / sr)
    return 10 * math.log10(spec[(freqs >= lo) & (freqs < hi)].sum())


def _with_bursts(noise, freq=8000.0, amp=0.2, every=0.5, length=0.05):
    x = noise.samples.copy()
    sr = noise.sr
    n = int(length * sr)
    burst = amp * np.sin(2 * np.pi * freq * np.arange(n) / sr) * np.hanning(n)
    for t0 in np.arange(0.5, noise.duration_s - length, every):
        i = int(t0 * sr)
        x[i:i + n] += burst[:, None]
    return x.astype(np.float64)


def test_cuts_harsh_bursts_but_not_lows():
    noise = pink_noise(10.0, dbfs=-20.0, seed=8)
    before = _with_bursts(noise) + sine(200, 10.0, dbfs=-20.0).samples
    after = run_stage(StreamDeHarsh(44100, 2, max_cut_db=4.0), before)
    assert _band_energy_db(before, 44100, 5000, 14000) - _band_energy_db(after, 44100, 5000, 14000) >= 1.5
    assert abs(_band_energy_db(before, 44100, 150, 250) - _band_energy_db(after, 44100, 150, 250)) < 0.1


def test_clean_material_untouched():
    noise = pink_noise(10.0, dbfs=-20.0, seed=9).samples.astype(np.float64)
    after = run_stage(StreamDeHarsh(44100, 2, max_cut_db=4.0), noise)
    assert abs(_band_energy_db(noise, 44100, 5000, 14000) - _band_energy_db(after, 44100, 5000, 14000)) < 0.5


def test_zero_cut_is_spectrally_flat():
    x = pink_noise(8.0, dbfs=-12.0, seed=10).samples.astype(np.float64)
    y = run_stage(StreamDeHarsh(44100, 2, max_cut_db=0.0), x)
    rms = lambda a: 20 * math.log10(np.sqrt(np.mean(a ** 2)))
    assert abs(rms(y) - rms(x)) < 0.05
    for lo in (125, 250, 500, 1000, 2000, 4000, 8000):
        assert abs(_band_energy_db(x, 44100, lo, 2 * lo) - _band_energy_db(y, 44100, lo, 2 * lo)) < 0.1


@pytest.mark.parametrize("seed", range(8))
def test_silence_after_music_stays_finite(seed):
    y = run_stage(StreamDeHarsh(44100, 2, max_cut_db=4.0), music_then_silence(seed).samples)
    assert np.isfinite(y).all()


def test_cut_change_ramps_without_a_click():
    x = _with_bursts(pink_noise(8.0, dbfs=-20.0, seed=11))
    d = StreamDeHarsh(44100, 2, max_cut_db=0.0)
    split = 4 * 44100 // 128 * 128
    first = np.vstack([d.process(x[i:i + 128]) for i in range(0, split, 128)])
    d.set_max_cut_db(6.0)
    second = np.vstack([d.process(x[i:i + 128]) for i in range(split, 8 * 44100 // 128 * 128, 128)])
    jump = lambda a: np.max(np.abs(np.diff(a[:, 0])))
    assert jump(second) <= 1.5 * jump(first)


def test_set_band_retunes_and_stays_finite():
    x = pink_noise(4.0, dbfs=-12.0, seed=12).samples.astype(np.float64)
    d = StreamDeHarsh(44100, 2, band_hz=(2700.0, 6000.0), max_cut_db=4.0)
    half = 2 * 44100 // 128 * 128
    a = np.vstack([d.process(x[i:i + 128]) for i in range(0, half, 128)])
    d.set_band(6000.0, 13500.0)
    b = np.vstack([d.process(x[i:i + 128]) for i in range(half, 4 * 44100 // 128 * 128, 128)])
    y = np.vstack([a, b])
    assert np.isfinite(y).all()
    rms = lambda s: 20 * math.log10(np.sqrt(np.mean(s ** 2)))
    assert abs(rms(y) - rms(x[: len(y)])) < 1.0


def test_chunking_independent():
    x = _with_bursts(pink_noise(4.0, dbfs=-20.0, seed=13))
    a = run_stage(StreamDeHarsh(44100, 2, max_cut_db=4.0), x, chunk=128)
    b = run_stage(StreamDeHarsh(44100, 2, max_cut_db=4.0), x, chunk=4096)
    assert np.max(np.abs(a - b)) < 1e-9


@pytest.mark.parametrize("sr,channels", [(32000, 2), (96000, 2), (44100, 1)])
def test_mono_and_other_sample_rates(sr, channels):
    x = pink_noise(3.0, sr=sr, channels=channels, dbfs=-20.0).samples.astype(np.float64)
    y = run_stage(StreamDeHarsh(sr, channels, max_cut_db=4.0), x)
    assert y.shape == x.shape and np.isfinite(y).all()


def test_sweeping_the_band_does_not_click_even_with_the_cut_off():
    """Review finding: moving the de-esser Frequency knob made ticks. Instant retuning left about -70 dBFS of
    artefacts above 12 kHz; gliding the band over 30 ms leaves about -92 dBFS."""
    sr = 44100
    t = np.arange(2 * sr) / sr
    tone = (0.1 * np.sin(2 * np.pi * 440 * t) + 0.05 * np.sin(2 * np.pi * 6500 * t))[:, None] * np.ones((1, 2))
    d = StreamDeHarsh(sr, 2, band_hz=(2700.0, 6000.0), max_cut_db=0.0)
    blocks = len(tone) // 1024
    out = []
    for i in range(blocks):
        f = 4000.0 + 6000.0 * i / blocks
        if i > 0:
            d.set_band(f / 1.5, min(f * 1.5, 0.9 * sr / 2))           # the knob moves once per block
        out.append(d.process(tone[i * 1024:(i + 1) * 1024]))
    y = np.vstack(out)[:, 0]
    spec = np.fft.rfft(y * np.hanning(len(y)))                       # window first: no wrap-around at the edges
    spec[np.fft.rfftfreq(len(y), 1 / sr) <= 12000] = 0               # keep only what a click would add
    residue = np.fft.irfft(spec, len(y))[2048:-2048]
    assert 20 * math.log10(np.max(np.abs(residue)) + 1e-12) < -80.0
