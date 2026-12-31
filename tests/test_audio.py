import numpy as np
import pytest
import soundfile as sf

from audora.audio import (Audio, AudioLoadError, load_audio, mp3_supported,
                          output_path, save_mp3, save_wav)
from signals import sine


def test_wav_round_trip_24bit(tmp_path):
    x = sine(1000, 1.0)
    p = tmp_path / "a.wav"
    save_wav(x, p)
    y = load_audio(p)
    assert y.sr == x.sr
    assert y.samples.shape == x.samples.shape
    assert np.max(np.abs(x.samples - y.samples)) < 1e-6


def test_mono_stays_mono(tmp_path):
    x = sine(1000, 1.0, channels=1)
    p = tmp_path / "m.wav"
    save_wav(x, p)
    y = load_audio(p)
    assert y.samples.shape == (x.frames, 1)
    assert y.channels == 1


def test_corrupt_file_raises_audio_load_error(tmp_path):
    p = tmp_path / "x.wav"
    p.write_text("this is not audio")
    with pytest.raises(AudioLoadError, match="x.wav"):
        load_audio(p)


def test_sample_rate_out_of_range_rejected(tmp_path):
    p = tmp_path / "low.wav"
    sf.write(p, np.zeros((22050, 2), dtype=np.float32), 22050, subtype="PCM_24")
    with pytest.raises(ValueError):
        load_audio(p)


def test_more_than_two_channels_rejected(tmp_path):
    p = tmp_path / "surround.wav"
    sf.write(p, np.zeros((44100, 3), dtype=np.float32), 44100, subtype="PCM_24")
    with pytest.raises(AudioLoadError):
        load_audio(p)


def test_output_path_never_equals_source(tmp_path):
    folder = tmp_path / "my songs"
    folder.mkdir()
    src = folder / "ü track.wav"
    first = output_path(src, folder, "wav")
    assert first.name == "ü track_audora.wav"
    assert first != src
    first.write_bytes(b"")
    assert output_path(src, folder, "wav").name == "ü track_audora_2.wav"


@pytest.mark.skipif(not mp3_supported(), reason="no MP3 encoder available")
def test_mp3_round_trip(tmp_path):
    x = sine(440, 2.0)
    p = tmp_path / "a.mp3"
    save_mp3(x, p)
    y = load_audio(p)
    assert y.sr == x.sr
    assert abs(y.duration_s - x.duration_s) < 0.1


@pytest.mark.skipif(not mp3_supported(), reason="no MP3 encoder available")
@pytest.mark.parametrize("sr,expected", [(96000, 48000), (88200, 44100)])
def test_mp3_from_high_sample_rate_is_resampled(tmp_path, sr, expected):
    x = sine(440, 2.0, sr=sr)
    p = tmp_path / "hi.mp3"
    save_mp3(x, p)
    y = load_audio(p)
    assert y.sr == expected and abs(y.duration_s - 2.0) < 0.15


def test_output_path_with_a_tag(tmp_path):
    folder = tmp_path / "my songs"
    folder.mkdir()
    src = folder / "ü track.wav"
    first = output_path(src, folder, "wav", "_Balanced_-14LUFS")
    assert first.name == "ü track_audora_Balanced_-14LUFS.wav"
    first.write_bytes(b"")
    assert output_path(src, folder, "wav", "_Balanced_-14LUFS").name == "ü track_audora_Balanced_-14LUFS_2.wav"
