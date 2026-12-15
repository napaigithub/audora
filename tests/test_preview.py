import numpy as np

from audora.audio import Audio
from audora.loudness import integrated_lufs
from audora.preview import loudness_matched_pair
from signals import fake_song, with_lufs


def test_loudness_matched_pair():
    song = fake_song(10.0)
    original, mastered = with_lufs(song, -9.0), with_lufs(song, -14.0)
    a, b = loudness_matched_pair(original, mastered)
    assert abs(integrated_lufs(a) + 14.0) < 0.1 and abs(integrated_lufs(b) + 14.0) < 0.1
    assert np.max(np.abs(a.samples)) < np.max(np.abs(original.samples))      # original was attenuated
    assert np.array_equal(b.samples, mastered.samples)                       # master untouched


def test_pair_never_boosts():
    song = fake_song(10.0)
    original, mastered = with_lufs(song, -16.0), with_lufs(song, -14.0)
    a, b = loudness_matched_pair(original, mastered)
    assert np.array_equal(a.samples, original.samples)
    assert abs(integrated_lufs(b) + 16.0) < 0.1
    assert np.max(np.abs(b.samples)) < np.max(np.abs(mastered.samples))


def test_equal_loudness_returns_both_unchanged():
    song = with_lufs(fake_song(10.0), -14.0)
    a, b = loudness_matched_pair(song, song)
    assert np.array_equal(a.samples, song.samples) and np.array_equal(b.samples, song.samples)


def test_silent_audio_is_returned_unchanged():
    silent = Audio(np.zeros((44100 * 3, 2), dtype=np.float32), 44100)
    song = fake_song(5.0)
    a, b = loudness_matched_pair(silent, song)
    assert np.array_equal(a.samples, silent.samples) and np.array_equal(b.samples, song.samples)
