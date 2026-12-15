import dataclasses
import math

import numpy as np
import pytest

from audora.analysis import analyze
from audora.audio import Audio
from audora.chain import MasterResult, MasterSettings
from audora.loudness import integrated_lufs
from audora.stream.chain import StreamChain, render_chain
from audora.stream.render import (EXCERPT_SECONDS, PreparedTrack, find_excerpt, prepare_track,
                                  refresh, render_to_target)
from audora.stream.tweaks import Tweaks
from signals import fake_song, music_then_silence, pink_noise, sine, with_lufs


def _loud_input() -> Audio:
    x = fake_song(20.0, seed=3)
    clipped = np.clip(x.samples * 4.0, -1.0, 1.0)
    clipped *= 10 ** ((-9.0 - integrated_lufs(Audio(clipped, x.sr))) / 20)
    return x.replace(clipped)


@pytest.fixture(scope="module")
def song():
    return fake_song(20.0)


@pytest.mark.parametrize("target", [-14.0, -11.0])
def test_hits_target_and_ceiling(song, target):
    r = render_to_target(song, MasterSettings(target_lufs=target))
    assert isinstance(r, MasterResult)
    assert abs(r.after.loudness_lufs - target) <= 0.3 and r.after.true_peak_dbtp <= -1.0 + 0.01


def test_default_settings_give_no_warnings_on_ordinary_music(song):
    assert render_to_target(song, MasterSettings()).warnings == []


def test_loud_target_keeps_the_ceiling_and_warns_when_unreachable(song):
    r = render_to_target(song, MasterSettings(target_lufs=-9.0))
    assert r.after.true_peak_dbtp <= -1.0 + 0.01
    assert abs(r.after.loudness_lufs + 9.0) <= 0.3 or any(w.startswith("Target") for w in r.warnings)


def test_already_loud_input_is_attenuated_not_crushed():
    x = _loud_input()
    assert 5.0 < analyze(x).crest_db < 8.5
    r = render_to_target(x, MasterSettings(target_lufs=-14.0))
    assert abs(r.after.loudness_lufs + 14.0) <= 0.3 and r.after.crest_db >= r.before.crest_db - 1.0


def test_already_loud_not_pushed_harder():
    r = render_to_target(_loud_input(), MasterSettings(target_lufs=-9.0))
    assert r.after.crest_db >= r.before.crest_db - 1.0 and r.after.true_peak_dbtp <= -1.0 + 0.01


def test_warns_when_target_needs_heavy_limiting():
    quiet = fake_song(20.0, seed=6)
    samples = quiet.samples * 0.05
    samples[::22050] += 0.9
    r = render_to_target(quiet.replace(samples), MasterSettings(target_lufs=-9.0))
    assert any(w.startswith("Target") and "-9" in w for w in r.warnings)
    assert r.after.true_peak_dbtp <= -1.0 + 0.01


def test_mono_stays_mono(song):
    mono = song.replace(song.samples[:, :1])
    r = render_to_target(mono, MasterSettings())
    assert r.audio.samples.shape == (mono.frames, 1) and abs(r.after.loudness_lufs + 14.0) <= 0.3


@pytest.mark.parametrize("sr", [32000, 96000])
def test_sample_rates_preserved(sr):
    r = render_to_target(fake_song(12.0, sr=sr, seed=5), MasterSettings())
    assert r.audio.sr == sr and abs(r.after.loudness_lufs + 14.0) <= 0.3
    assert r.after.true_peak_dbtp <= -1.0 + 0.01


def test_over_full_scale_input():
    x = fake_song(15.0)
    loud = x.replace(x.samples * 4.0)
    r = render_to_target(loud, MasterSettings())
    assert np.isfinite(r.audio.samples).all() and r.after.true_peak_dbtp <= -1.0 + 0.01


@pytest.mark.parametrize("seed", range(4))
def test_music_then_digital_silence_masters_cleanly(seed):
    r = render_to_target(music_then_silence(seed), MasterSettings())
    assert np.isfinite(r.audio.samples).all()
    assert np.max(np.abs(r.audio.samples[-22050:])) < 1e-3
    assert abs(r.after.loudness_lufs + 14.0) <= 0.3


def test_silent_short_and_unknown_style_raise():
    silent = Audio(np.zeros((5 * 44100, 2), dtype=np.float32), 44100)
    with pytest.raises(ValueError, match="too short or silent"):
        render_to_target(silent, MasterSettings())
    with pytest.raises(ValueError, match="too short or silent"):
        render_to_target(sine(997, 0.5), MasterSettings())
    with pytest.raises(ValueError, match="nope"):
        render_to_target(fake_song(5.0), MasterSettings(style="nope"))


def test_warns_on_poor_mono_compatibility():
    x = fake_song(15.0)
    odd = x.replace(np.stack([x.samples[:, 0], -0.8 * x.samples[:, 0] + 0.2 * x.samples[:, 1]], axis=1))
    r = render_to_target(odd, MasterSettings())
    assert r.before.correlation < 0.0 and any(w.startswith("Mono") for w in r.warnings)


def test_original_not_mutated():
    x = fake_song(10.0)
    snapshot = x.samples.copy()
    render_to_target(x, MasterSettings())
    assert np.array_equal(x.samples, snapshot)


def test_reference_sets_loudness_and_tone():
    reference = with_lufs(fake_song(15.0, seed=33), -11.0)
    r = render_to_target(fake_song(15.0, seed=34), MasterSettings(), reference=reference)
    assert abs(r.after.loudness_lufs + 11.0) <= 0.3 and any("reference" in w.lower() for w in r.warnings)


def test_compression_does_not_change_tone(song):
    on = render_to_target(song, MasterSettings(), Tweaks())
    off = render_to_target(song, MasterSettings(), Tweaks(compression_pct=-100.0))
    shift = np.array(on.after.band_db) - np.array(off.after.band_db)
    assert np.max(np.abs(shift)) <= 0.7


def test_find_excerpt_picks_a_typical_window_and_covers_short_tracks():
    sr = 44100
    x = fake_song(150.0, seed=2)
    s = x.samples.copy()
    third = x.frames // 3
    s[:third] *= 10 ** (-10 / 20)                  # quiet, normal, loud thirds
    s[2 * third:] *= 10 ** (10 / 20)
    track = x.replace(s)
    a, b = find_excerpt(track)
    assert b - a == int(EXCERPT_SECONDS * sr) and 0 <= a and b <= track.frames
    window = lambda lo: integrated_lufs(track.replace(track.samples[lo:lo + b - a]))
    assert window(0) + 3.0 < window(a) < window(2 * third) - 3.0        # neither the quietest nor the loudest part
    assert find_excerpt(fake_song(20.0)) == (0, 20 * sr)


def test_prepared_gain_lands_close_on_the_whole_track():
    sr = 44100
    x = fake_song(90.0, seed=4)
    s = x.samples.copy()
    s[45 * sr:] *= 10 ** (8 / 20)
    track = x.replace(s)
    prepared = prepare_track(track, MasterSettings())
    assert isinstance(prepared, PreparedTrack) and prepared.tweaks == Tweaks()
    chain = StreamChain(prepared.plan, prepared.tweaks, prepared.gain_db, prepared.makeups_db)
    out = render_chain(chain, track)
    assert abs(integrated_lufs(out) + 14.0) <= 0.6


def test_refresh_tracks_the_loudness_change_of_a_knob(song):
    prepared = prepare_track(song, MasterSettings())
    tweaks = Tweaks(eq_low_db=6.0)
    new = refresh(song, prepared, tweaks)
    assert new.tweaks == tweaks and new.gain_db != prepared.gain_db
    out = render_chain(StreamChain(new.plan, tweaks, new.gain_db, new.makeups_db), song)
    assert abs(integrated_lufs(out) + 14.0) <= 0.5


def test_loudness_knob_shifts_the_gain_by_exactly_the_target_difference(song):
    prepared = prepare_track(song, MasterSettings())
    louder = refresh(song, prepared, Tweaks(loudness_lufs=-11.0))
    assert louder.gain_db - prepared.gain_db == pytest.approx(3.0, abs=1e-9)
    assert louder.makeups_db == prepared.makeups_db


def test_render_to_target_with_tweaks_and_a_prepared_track(song):
    tweaks = Tweaks(presence_db=3.0, stereo_pct=40.0)
    prepared = prepare_track(song, MasterSettings(), tweaks)
    r = render_to_target(song, MasterSettings(), tweaks, prepared=prepared)
    assert abs(r.after.loudness_lufs + 14.0) <= 0.3
    plain = render_to_target(song, MasterSettings())
    assert not np.allclose(r.audio.samples, plain.audio.samples)
