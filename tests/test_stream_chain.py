import math
import os
import time

import numpy as np
import pytest

from audora.analysis import analyze
from audora.audio import Audio
from audora.chain import MasterSettings
from audora.dsp.eq import plan_eq
from audora.loudness import integrated_lufs, true_peak_dbtp
from audora.stream.chain import StreamChain, render_chain
from audora.stream.core import QUANTUM
from audora.stream.plan import build_plan
from audora.stream.tweaks import KNOB_RANGES, Tweaks
from audora.styles import STYLES
from signals import fake_song, music_then_silence, pink_noise, sine


def _loud_input() -> Audio:
    x = fake_song(20.0, seed=3)
    clipped = np.clip(x.samples * 4.0, -1.0, 1.0)
    clipped *= 10 ** ((-9.0 - integrated_lufs(Audio(clipped, x.sr))) / 20)
    return x.replace(clipped)


def _feed(chain, audio, chunk):
    return np.vstack([chain.process(audio.samples[i:i + chunk]) for i in range(0, audio.frames, chunk)])


def _extremes():
    lows = {k: lo for k, (lo, hi) in KNOB_RANGES.items()}
    highs = {k: hi for k, (lo, hi) in KNOB_RANGES.items()}
    return Tweaks(**lows), Tweaks(**highs)


def test_plan_makes_the_same_decisions_as_the_offline_master():
    x = fake_song(10.0)
    plan = build_plan(x, MasterSettings())
    style = STYLES["balanced"]
    assert plan.eq_bands == tuple(plan_eq(analyze(x), style.target_db, style.eq_strength))
    assert plan.comp_strength == 1.0 and plan.target_lufs == -14.0 and len(plan.comp_bands) == 3
    assert build_plan(_loud_input(), MasterSettings()).comp_strength == 0.0
    ref = fake_song(8.0, seed=9)
    ref_plan = build_plan(x, MasterSettings(), reference=ref)
    assert ref_plan.eq_bands == tuple(plan_eq(analyze(x), analyze(ref).band_db, style.eq_strength))
    assert ref_plan.target_lufs == pytest.approx(analyze(ref).loudness_lufs)
    assert any("reference" in w.lower() for w in ref_plan.warnings)


def test_plan_errors_match_the_offline_master():
    silent = Audio(np.zeros((5 * 44100, 2), dtype=np.float32), 44100)
    with pytest.raises(ValueError, match="too short or silent"):
        build_plan(silent, MasterSettings())
    with pytest.raises(ValueError, match="too short or silent"):
        build_plan(sine(997, 0.5), MasterSettings())
    with pytest.raises(ValueError, match="nope"):
        build_plan(fake_song(5.0), MasterSettings(style="nope"))
    with pytest.raises(ValueError, match="[Rr]eference"):
        build_plan(fake_song(5.0), MasterSettings(), reference=sine(997, 0.5))


def test_poor_mono_compatibility_is_noted_in_the_plan():
    x = fake_song(10.0)
    odd = x.replace(np.stack([x.samples[:, 0], -0.8 * x.samples[:, 0] + 0.2 * x.samples[:, 1]], axis=1))
    assert any(w.startswith("Mono") for w in build_plan(odd, MasterSettings()).warnings)
    assert not any(w.startswith("Mono") for w in build_plan(x, MasterSettings()).warnings)


def test_output_independent_of_chunking():
    x = fake_song(6.0)
    plan = build_plan(x, MasterSettings())
    outs = [_feed(StreamChain(plan, Tweaks(), gain_db=6.0), x, c) for c in (256, 1024, 4000)]
    for o in outs[1:]:
        assert o.shape == outs[0].shape and np.max(np.abs(o - outs[0])) < 1e-5


def test_latency_is_the_sum_of_its_parts():
    chain = StreamChain(build_plan(fake_song(5.0), MasterSettings()))
    assert chain.latency == QUANTUM - 1 + chain._sat.latency + chain._limiter.latency


def test_setting_the_default_knobs_is_a_no_op():
    x = fake_song(5.0)
    plan = build_plan(x, MasterSettings())
    a = _feed(StreamChain(plan, Tweaks()), x, 1024)
    b_chain = StreamChain(plan, Tweaks())
    b_chain.set_tweaks(Tweaks())
    assert np.array_equal(_feed(b_chain, x, 1024), a)


def test_a_knob_move_is_heard_smoothly():
    sr = 44100
    noise = pink_noise(4.0, dbfs=-20.0, seed=21)
    plan = build_plan(fake_song(6.0), MasterSettings())
    chain = StreamChain(plan, Tweaks())
    half = 2 * sr
    first = np.vstack([chain.process(noise.samples[i:i + 1024]) for i in range(0, half, 1024)])
    chain.set_tweaks(Tweaks(eq_high_db=6.0))
    second = np.vstack([chain.process(noise.samples[i:i + 1024]) for i in range(half, 4 * sr, 1024)])
    y = np.vstack([first, second])

    def band_db(a):
        spec = np.abs(np.fft.rfft(a[:, 0].astype(np.float64))) ** 2
        f = np.fft.rfftfreq(len(a), 1 / sr)
        return 10 * math.log10(spec[(f > 6000) & (f < 14000)].sum())

    assert band_db(y[3 * sr:]) - band_db(y[sr:2 * sr]) >= 4.0
    jump = lambda a: np.max(np.abs(np.diff(a[:, 0])))
    around = y[half - 441: half + 1323]
    assert jump(around) <= 2.0 * jump(y[sr // 2: sr // 2 + 1764])


@pytest.mark.parametrize("config", ["stereo44", "mono", "sr32", "sr96"])
@pytest.mark.parametrize("which", [0, 1])
def test_extreme_knobs_stay_finite_and_under_the_ceiling(config, which):
    sr = {"sr32": 32000, "sr96": 96000}.get(config, 44100)
    x = fake_song(6.0, sr=sr)
    if config == "mono":
        x = x.replace(x.samples[:, :1])
    plan = build_plan(x, MasterSettings())
    out = render_chain(StreamChain(plan, _extremes()[which], gain_db=10.0), x)
    assert out.sr == sr and out.samples.shape == x.samples.shape
    assert np.isfinite(out.samples).all() and true_peak_dbtp(out) <= -1.0 + 0.01


@pytest.mark.parametrize("seed", range(4))
def test_music_then_digital_silence_is_finite(seed):
    x = music_then_silence(seed)
    out = render_chain(StreamChain(build_plan(x, MasterSettings()), Tweaks(), gain_db=10.0), x)
    assert np.isfinite(out.samples).all()


def test_speed_at_least_10x_real_time():
    x = pink_noise(30.0, sr=48000, dbfs=-14.0, seed=5)
    plan = build_plan(x, MasterSettings())
    best = float("inf")
    for _ in range(3):                    # the container's speed varies by about 15% from run to run: best of three
        chain = StreamChain(plan, Tweaks())
        start = time.perf_counter()
        for i in range(0, x.frames, 1024):
            chain.process(x.samples[i:i + 1024])
        best = min(best, time.perf_counter() - start)
        if best < 3.0:
            break
    assert best < (6.0 if os.environ.get("CI") else 3.0)


def test_render_chain_keeps_length_and_can_be_cancelled():
    x = fake_song(5.0)
    chain = StreamChain(build_plan(x, MasterSettings()), Tweaks(), gain_db=3.0)
    calls = []
    out = render_chain(chain, x, progress=lambda done, total: calls.append((done, total)))
    assert out.frames == x.frames and calls and calls[-1][0] == calls[-1][1]
    stopped = render_chain(StreamChain(build_plan(x, MasterSettings())), x, cancel=lambda: True)
    assert stopped.frames <= x.frames and np.isfinite(stopped.samples).all()
