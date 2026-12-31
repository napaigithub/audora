import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest

from audora.analysis import analyze
from audora.dsp.dynamics import BandComp, plan_compression
from audora.stream.compressor import StreamMultibandCompressor, measure_level_loss
from audora.stream.core import run_stage
from signals import fake_song, pink_noise

STYLE = SimpleNamespace(comp_ratio=1.8)


def _db(a):
    return 20 * math.log10(np.sqrt(np.mean(np.asarray(a, dtype=np.float64) ** 2)))


def _band_shift(audio, bands):
    out = run_stage(StreamMultibandCompressor(audio.sr, 2, bands), audio.samples)
    return np.array(analyze(audio.replace(out)).band_db) - np.array(analyze(audio).band_db)


@pytest.fixture(scope="module")
def song():
    audio = fake_song(15.0, seed=3)
    return audio, plan_compression(audio, analyze(audio), STYLE)


def test_ratio_one_preserves_level():
    x = pink_noise(5.0, dbfs=-12.0, seed=8)
    flat = BandComp(-30.0, 1.0, 10.0, 100.0)
    out = run_stage(StreamMultibandCompressor(44100, 2, [flat, flat, flat]), x.samples)
    assert abs(_db(out) - _db(x.samples)) < 0.1


def test_wrong_band_count_raises():
    with pytest.raises(ValueError):
        StreamMultibandCompressor(44100, 2, [BandComp(-20, 2, 10, 100)])
    mb = StreamMultibandCompressor(44100, 2, [BandComp(-20, 2, 10, 100)] * 3)
    with pytest.raises(ValueError):
        mb.set_bands([BandComp(-20, 2, 10, 100)])


def test_compression_without_makeup_shifts_the_tone(song):
    audio, bands = song
    shift = _band_shift(audio, bands)
    assert shift[6] < -0.8 and shift[0] > 1.0          # top band duller, bass heavier: the defect


def test_makeup_from_measured_loss_is_tone_neutral(song):
    audio, bands = song
    loss = measure_level_loss(audio.samples, audio.sr, bands)
    fixed = [dataclasses.replace(b, makeup_db=l) for b, l in zip(bands, loss)]
    assert np.max(np.abs(_band_shift(audio, fixed))) <= 0.5


def test_measure_level_loss_is_non_negative_and_largest_for_the_peaky_top_band(song):
    audio, bands = song
    loss = measure_level_loss(audio.samples, audio.sr, bands)
    assert len(loss) == 3 and min(loss) >= 0.0 and loss[2] > loss[0]
    ones = [dataclasses.replace(b, ratio=1.0) for b in bands]
    assert measure_level_loss(audio.samples, audio.sr, ones) == pytest.approx([0.0, 0.0, 0.0], abs=0.01)


def test_chunking_independent(song):
    audio, bands = song
    x = audio.samples[: 44100 * 4]
    a = run_stage(StreamMultibandCompressor(44100, 2, bands), x, chunk=128)
    b = run_stage(StreamMultibandCompressor(44100, 2, bands), x, chunk=4096)
    assert np.max(np.abs(a - b)) < 1e-9
