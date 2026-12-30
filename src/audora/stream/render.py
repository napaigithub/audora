"""Whole-track work: calibration, loudness solving, and rendering a master to its target."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Callable

import numpy as np

from audora.analysis import analyze
from audora.audio import Audio
from audora.chain import MasterResult, MasterSettings
from audora.loudness import _energy_cumsums, integrated_lufs, true_peak_dbtp
from audora.stream.chain import StreamChain, comp_bands_for, render_chain
from audora.stream.compressor import measure_level_loss
from audora.stream.core import run_stage
from audora.stream.eq import StreamEQ
from audora.stream.plan import TrackPlan, build_plan
from audora.stream.tweaks import Tweaks, params_for

class RenderCancelled(Exception):
    """The caller asked for the work to stop; no (partial) result is returned."""


EXCERPT_SECONDS = 60.0
ACCEPT_LU = 0.1                 # a pass is accepted when loudness is this close to the target
ESTIMATE_ACCEPT_LU = 0.3        # the excerpt estimate only needs to be close; the full passes refine it
OFFLINE_CHUNK = 16384           # bigger blocks make offline passes faster (less per-call overhead)
MAX_PASSES = 3
HEAVY_LIMITING_DB = 6.0
_FADE_S = 0.003                 # the last few ms of an exported file ease to zero


@dataclass(frozen=True)
class PreparedTrack:
    plan: TrackPlan
    tweaks: Tweaks
    makeups_db: tuple[float, float, float]      # compressor band make-up that keeps the tone neutral
    gain_db: float                              # loudness gain before the limiter, for `tweaks`
    excerpt: tuple[int, int]                    # frame range of a typical EXCERPT_SECONDS
    excerpt_lufs: float                         # master loudness of the excerpt at gain_db


def find_excerpt(audio: Audio, seconds: float = EXCERPT_SECONDS) -> tuple[int, int]:
    """A typical `seconds` of the track (the whole track when it is shorter): the window, on a 5 s grid,
    whose energy is the median. The loudest minute is a poor stand-in for the whole song because the
    limiter works hardest there; a typical minute predicts the whole-track loudness far better."""
    win = int(round(seconds * audio.sr))
    if audio.frames <= win:
        return 0, audio.frames
    cs = _energy_cumsums(audio)
    starts = np.unique(np.append(np.arange(0, audio.frames - win + 1, 5 * audio.sr), audio.frames - win))
    energy = ((cs[starts + win] - cs[starts]) / win).sum(axis=1)
    a = int(starts[np.argsort(energy)[len(energy) // 2]])
    return a, a + win


def _target(plan: TrackPlan, tweaks: Tweaks) -> float:
    return tweaks.loudness_lufs if tweaks.loudness_lufs is not None else plan.target_lufs


def _makeup_key(t: Tweaks) -> tuple:
    return (t.eq_low_db, t.eq_mid_db, t.eq_high_db, t.presence_db, t.compression_pct, t.character)


def _same_sound(a: Tweaks, b: Tweaks) -> bool:
    return dataclasses.replace(a, loudness_lufs=None) == dataclasses.replace(b, loudness_lufs=None)


def _makeups(audio: Audio, plan: TrackPlan, tweaks: Tweaks, excerpt: tuple[int, int]) -> tuple[float, ...]:
    """Make-up per compressor band: measured on the excerpt as it reaches the compressor (after the EQ)."""
    params = params_for(plan.style, plan.settings, plan.comp_strength, tweaks, plan.sr)
    eq = StreamEQ(plan.sr, plan.channels, list(plan.eq_bands) + list(params.manual_eq))
    after_eq = run_stage(eq, audio.samples[excerpt[0]:excerpt[1]])
    bands = comp_bands_for(plan, params, (0.0, 0.0, 0.0))
    return tuple(measure_level_loss(after_eq, plan.sr, bands))


def finish_render(out: Audio, ceiling_dbtp: float) -> Audio:
    return finish_render_measured(out, ceiling_dbtp)[0]


def finish_render_measured(out: Audio, ceiling_dbtp: float) -> tuple[Audio, float]:
    """Make a finished file safe to write, and say what its true peak (dBTP) now is (so nobody measures it
    again: it is the slowest measurement). The chain's tail is cut where the input ended, which leaves a step
    the limiter never saw: ease the last few ms to zero so the step cannot overshoot, then, as a last
    guarantee, scale the whole file down if its true peak is still above the ceiling."""
    n = min(out.frames, int(round(_FADE_S * out.sr)))
    samples = out.samples.copy()
    if n > 1:
        samples[-n:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32)))[:, None]
    result = out.replace(samples)
    peak = true_peak_dbtp(result)
    if np.isfinite(peak) and peak > ceiling_dbtp + 0.005:
        scale = np.float32(10.0 ** ((ceiling_dbtp - peak) / 20.0))
        result = result.replace(result.samples * scale)
        peak += 20.0 * float(np.log10(scale))
    return result, peak


def _pass(plan: TrackPlan, tweaks: Tweaks, gain_db: float, makeups, x: Audio, progress=None, cancel=None,
          finish: bool = False):
    chain = StreamChain(plan, tweaks, gain_db, makeups)
    out = render_chain(chain, x, chunk=OFFLINE_CHUNK, progress=progress, cancel=cancel)
    if cancel is not None and cancel():
        raise RenderCancelled()
    peak = None
    if finish:
        out, peak = finish_render_measured(out, plan.settings.ceiling_dbtp)
    return out, chain.max_gain_reduction_db, peak


def _solve(x: Audio, plan: TrackPlan, tweaks: Tweaks, makeups, target: float, gain_db: float,
           progress=None, cancel=None, accept_lu: float = ACCEPT_LU, finish: bool = False):
    """Passes until the master's loudness is within `accept_lu` of the target (at most MAX_PASSES).
    Returns (gain_db, audio of the last pass, its largest limiter reduction, remaining error, its true peak
    when `finish` is set)."""
    out, reduction, error, peak = x, 0.0, float("inf"), None
    for _ in range(MAX_PASSES):
        out, reduction, peak = _pass(plan, tweaks, gain_db, makeups, x, progress, cancel, finish)
        error = target - integrated_lufs(out)
        if abs(error) <= accept_lu:
            break
        gain_db += error
    return gain_db, out, reduction, error, peak


def prepare_track(audio: Audio, settings: MasterSettings, tweaks: Tweaks = Tweaks(),
                  reference: Audio | None = None, progress=None, cancel=None) -> PreparedTrack:
    """Plan the track, calibrate the compressor make-up and estimate the loudness gain from a typical
    minute (fast enough to wait for; `render_to_target` makes it exact on the whole track)."""
    tweaks = tweaks.clamped()
    plan = build_plan(audio, settings, reference)
    excerpt = find_excerpt(audio)
    makeups = _makeups(audio, plan, tweaks, excerpt)
    ex = audio.replace(audio.samples[excerpt[0]:excerpt[1]])
    in_excerpt = integrated_lufs(ex)
    target = _target(plan, tweaks)
    # the excerpt is louder than the track as a whole: ask it to be louder by the same amount
    excerpt_target = target + (in_excerpt - plan.before.loudness_lufs)
    gain, out, *_ = _solve(ex, plan, tweaks, makeups, excerpt_target, target - plan.before.loudness_lufs,
                             progress, cancel, accept_lu=ESTIMATE_ACCEPT_LU)
    return PreparedTrack(plan, tweaks, makeups, gain, excerpt, integrated_lufs(out))


def refresh(audio: Audio, prepared: PreparedTrack, tweaks: Tweaks, seconds: float = EXCERPT_SECONDS,
            cancel: Callable[[], bool] | None = None) -> PreparedTrack:
    """Update a prepared track for new knob settings, quickly: new make-up where the compressor's input
    changed, and the gain corrected by the loudness change measured on the first `seconds` of the excerpt.
    The gain starts from "the target difference in dB" and is then corrected by what the chain really does
    (the limiter makes 1 dB of gain worth less than 1 LU at loud targets). `cancel` returning True stops the
    work with RenderCancelled."""
    tweaks = tweaks.clamped()
    plan, old = prepared.plan, prepared.tweaks
    target_delta = _target(plan, tweaks) - _target(plan, old)
    if old == tweaks:
        return prepared
    if cancel is not None and cancel():
        raise RenderCancelled()
    makeups = (prepared.makeups_db if _makeup_key(old) == _makeup_key(tweaks)
               else _makeups(audio, plan, tweaks, prepared.excerpt))
    a = prepared.excerpt[0]
    b = min(prepared.excerpt[1], a + int(round(seconds * plan.sr)))
    window = audio.replace(audio.samples[a:b])
    guess = prepared.gain_db + target_delta
    before, *_ = _pass(plan, old, prepared.gain_db, prepared.makeups_db, window, cancel=cancel)
    want = integrated_lufs(before) + target_delta                  # the same loudness as before, moved by the target change
    gain = guess
    for _ in range(MAX_PASSES):                                    # where the limiter works hard, 1 dB of gain is worth
        after, *_ = _pass(plan, tweaks, gain, makeups, window, cancel=cancel)      # less than 1 LU, so measure and correct (secant)
        error = want - integrated_lufs(after)
        if abs(error) <= ACCEPT_LU:
            break
        gain += error
    return PreparedTrack(plan, tweaks, makeups, gain, prepared.excerpt, prepared.excerpt_lufs + target_delta)


def render_to_target(audio: Audio, settings: MasterSettings, tweaks: Tweaks = Tweaks(),
                     reference: Audio | None = None, prepared: PreparedTrack | None = None,
                     progress: Callable[[int, int], None] | None = None,
                     cancel: Callable[[], bool] | None = None) -> MasterResult:
    """The exact master: passes over the whole track until its loudness is within ACCEPT_LU of the target,
    returning the audio of the accepted pass."""
    tweaks = tweaks.clamped()
    # a prepared track is only reused when everything it was planned for still holds
    if (prepared is None or prepared.tweaks != tweaks or prepared.plan.settings != settings
            or reference is not None):
        prepared = prepare_track(audio, settings, tweaks, reference, cancel=cancel)
    plan = prepared.plan
    target = _target(plan, tweaks)
    gain, out, reduction, error, peak = _solve(audio, plan, tweaks, prepared.makeups_db, target,
                                         prepared.gain_db, progress, cancel, finish=True)
    if not np.isfinite(out.samples).all():
        raise RuntimeError("Mastering produced invalid audio (NaN or infinity); nothing was written")
    warnings = [w for w in plan.warnings if w.startswith("Matched")]
    if reduction > HEAVY_LIMITING_DB:
        warnings.append(f"Target {target:g} LUFS needs heavy limiting; dynamics will be reduced")
    if abs(error) > 0.3:
        warnings.append(f"Target {target:g} LUFS is not reachable under the "
                        f"{plan.settings.ceiling_dbtp:g} dBTP ceiling; got {target - error:.1f} LUFS")
    warnings += [w for w in plan.warnings if not w.startswith("Matched")]
    return MasterResult(audio=out, before=plan.before, after=analyze(out, true_peak_dbtp=peak), warnings=warnings)
