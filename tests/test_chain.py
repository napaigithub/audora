import os

import numpy as np
import pytest

from audora.analysis import analyze
from audora.audio import Audio
from audora.chain import MasterResult, MasterSettings, master
from audora.loudness import integrated_lufs
from audora.styles import STYLES, TARGETS
from signals import fake_song, music_then_silence, pink_noise, sine


def _loud_input() -> Audio:
    """A track that is already about -9 LUFS with a low crest factor, like a loud Suno export."""
    x = fake_song(20.0, seed=3)
    clipped = np.clip(x.samples * 4.0, -1.0, 1.0)
    clipped *= 10 ** ((-9.0 - integrated_lufs(Audio(clipped, x.sr))) / 20)
    return x.replace(clipped)


def _wrapped(mono_sr: int, dur: float = 12.0) -> Audio:
    return fake_song(dur, sr=mono_sr, seed=5)


def test_style_and_target_tables():
    assert set(STYLES) == {"warm", "balanced", "open"}
    assert TARGETS == {"streaming": -14.0, "louder": -11.0, "loud": -9.0}
    assert STYLES["balanced"].target_db == (3, 3, 1, 0, -1, -3, -6)


@pytest.mark.parametrize("target", [-14.0, -11.0])
def test_hits_target_and_ceiling(target):
    result = master(fake_song(20.0), MasterSettings(target_lufs=target))
    assert isinstance(result, MasterResult)
    assert abs(result.after.loudness_lufs - target) <= 0.3
    assert result.after.true_peak_dbtp <= -1.0 + 0.01


def test_default_settings_give_no_warnings_on_ordinary_music():
    assert master(fake_song(20.0)).warnings == []


def test_loud_target_keeps_the_ceiling_and_warns_if_it_cannot_be_reached_cleanly():
    result = master(fake_song(20.0), MasterSettings(target_lufs=-9.0))
    assert result.after.true_peak_dbtp <= -1.0 + 0.01
    on_target = abs(result.after.loudness_lufs + 9.0) <= 0.3
    assert on_target or any(w.startswith("Target") for w in result.warnings)


def test_already_loud_input_is_attenuated_not_crushed():
    x = _loud_input()
    assert 5.0 < analyze(x).crest_db < 8.5
    result = master(x, MasterSettings(target_lufs=-14.0))
    assert abs(result.after.loudness_lufs + 14.0) <= 0.3
    assert result.after.crest_db >= result.before.crest_db - 1.0


def test_already_loud_not_pushed_harder():
    result = master(_loud_input(), MasterSettings(target_lufs=-9.0))
    assert result.after.crest_db >= result.before.crest_db - 1.0
    assert result.after.true_peak_dbtp <= -1.0 + 0.01


def test_warns_when_target_needs_heavy_limiting():
    quiet = fake_song(20.0, seed=6)
    samples = quiet.samples * 0.05
    samples[::22050] += 0.9                                     # sparse loud clicks: huge crest factor
    result = master(quiet.replace(samples), MasterSettings(target_lufs=-9.0))
    assert any(w.startswith("Target") and "-9" in w for w in result.warnings)
    assert result.after.true_peak_dbtp <= -1.0 + 0.01


def test_mono_stays_mono():
    x = fake_song(20.0)
    mono = x.replace(x.samples[:, :1])
    result = master(mono)
    assert result.audio.samples.shape == (mono.frames, 1)
    assert abs(result.after.loudness_lufs + 14.0) <= 0.3


@pytest.mark.parametrize("sr", [32000, 96000])
def test_sample_rates_preserved(sr):
    result = master(_wrapped(sr))
    assert result.audio.sr == sr
    assert abs(result.after.loudness_lufs + 14.0) <= 0.3
    assert result.after.true_peak_dbtp <= -1.0 + 0.01


def test_over_full_scale_input():
    x = fake_song(15.0)
    loud = x.replace(x.samples * 4.0)
    assert np.max(np.abs(loud.samples)) > 1.5
    result = master(loud)
    assert np.isfinite(result.audio.samples).all()
    assert result.after.true_peak_dbtp <= -1.0 + 0.01


def test_silent_or_short_raises():
    silent = Audio(np.zeros((5 * 44100, 2), dtype=np.float32), 44100)
    with pytest.raises(ValueError, match="too short or silent"):
        master(silent)
    with pytest.raises(ValueError, match="too short or silent"):
        master(sine(997, 0.5))


def test_unknown_style_raises():
    with pytest.raises(ValueError, match="nope"):
        master(fake_song(5.0), MasterSettings(style="nope"))


def test_warns_on_poor_mono_compatibility():
    x = fake_song(15.0)
    left, other = x.samples[:, 0], x.samples[:, 1]
    right = -0.8 * left + 0.2 * other
    odd = x.replace(np.stack([left, right], axis=1))
    result = master(odd)
    assert result.before.correlation < 0.0
    assert any(w.startswith("Mono") for w in result.warnings)
    assert not any(w.startswith("Mono") for w in master(fake_song(15.0)).warnings)


def test_original_not_mutated():
    x = fake_song(10.0)
    snapshot = x.samples.copy()
    master(x)
    assert np.array_equal(x.samples, snapshot)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_music_then_digital_silence_masters_cleanly(seed):
    result = master(music_then_silence(seed))
    assert np.isfinite(result.audio.samples).all()
    assert np.max(np.abs(result.audio.samples[-22050:])) < 1e-3          # the silent tail stays silent
    assert abs(result.after.loudness_lufs + 14.0) <= 0.3


def test_master_refuses_to_return_invalid_audio(monkeypatch):
    import audora.stream.render as render
    monkeypatch.setattr(render, "finish_render_measured",
                        lambda out, ceiling: (out.replace(out.samples * np.float32("nan")), 0.0))
    with pytest.raises(RuntimeError, match="invalid"):
        master(fake_song(5.0))


def test_master_with_tweaks_matches_render_to_target():
    from audora.stream.render import render_to_target
    from audora.stream.tweaks import Tweaks
    x = fake_song(8.0, seed=71)
    t = Tweaks(presence_db=3.0, saturation=0.5)
    a = master(x, MasterSettings(), tweaks=t)
    b = render_to_target(x, MasterSettings(), t)
    assert np.array_equal(a.audio.samples, b.audio.samples)


def _chain_seconds_per_30s_of_audio() -> float:
    """How long this machine takes to run the live chain over 30 s of audio (best of 2)."""
    import time
    from audora.stream.chain import StreamChain
    from audora.stream.plan import build_plan
    from audora.stream.tweaks import Tweaks
    x = pink_noise(30.0, sr=48000, dbfs=-14.0, seed=5)
    plan = build_plan(x, MasterSettings())
    best = float("inf")
    for _ in range(2):
        chain = StreamChain(plan, Tweaks())
        start = time.perf_counter()
        for i in range(0, x.frames, 1024):
            chain.process(x.samples[i:i + 1024])
        best = min(best, time.perf_counter() - start)
    return best


def test_export_of_a_four_minute_song_is_fast():
    """Spec: under 30 s on the development container, where the chain runs 30 s of audio in about 2.5 s. The
    container's speed drifts by 30% or more over a session, so the limit scales with a measurement of the
    machine made just before (12x the chain's 30 s time, never under 30 s)."""
    import time
    calibration = _chain_seconds_per_30s_of_audio()
    limit = max(30.0, 12.0 * calibration) * (2.0 if os.environ.get("CI") else 1.0)
    x = fake_song(240.0, seed=72)
    start = time.perf_counter()
    result = master(x)
    elapsed = time.perf_counter() - start
    assert abs(result.after.loudness_lufs + 14.0) <= 0.3
    assert elapsed < limit, f"{elapsed:.1f} s for a 4-minute song (limit {limit:.1f} s; chain calibration {calibration:.2f} s)"
