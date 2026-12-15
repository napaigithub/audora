"""The whole-track plan: what the automatic master decides about one track before any audio moves."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from audora.analysis import Analysis, analyze
from audora.audio import MAX_SAMPLE_RATE, MIN_SAMPLE_RATE, Audio
from audora.chain import MIN_DURATION_S, MasterSettings, _analyze_reference
from audora.dsp.dynamics import BandComp, plan_compression
from audora.dsp.eq import EqBand, plan_eq
from audora.dsp.highs import scale_deharsh
from audora.stream.core import run_stage
from audora.stream.eq import StreamEQ
from audora.styles import STYLES, Style


@dataclass(frozen=True)
class TrackPlan:
    sr: int
    channels: int
    style: Style
    settings: MasterSettings
    before: Analysis
    eq_bands: tuple[EqBand, ...]            # automatic EQ (the style's tone, or the reference's)
    comp_bands: tuple[BandComp, ...]        # thresholds and times; ratio is the style's, make-up is 0
    comp_strength: float                    # 1.0, or 0.0 when the track is already limited
    deharsh_cut_db: float
    target_lufs: float                      # the reference's loudness when a reference is used
    warnings: tuple[str, ...]


def build_plan(audio: Audio, settings: MasterSettings, reference: Audio | None = None) -> TrackPlan:
    if settings.style not in STYLES:
        raise ValueError(f"Unknown style {settings.style!r}; choose one of {sorted(STYLES)}")
    style = STYLES[settings.style]
    if not MIN_SAMPLE_RATE <= audio.sr <= MAX_SAMPLE_RATE:
        raise ValueError(f"Sample rate {audio.sr} Hz is outside {MIN_SAMPLE_RATE}-{MAX_SAMPLE_RATE} Hz")
    if audio.duration_s < MIN_DURATION_S:
        raise ValueError(f"Track too short or silent to master (needs at least {MIN_DURATION_S:g} s)")
    ref = _analyze_reference(reference) if reference is not None else None
    before = analyze(audio)                       # raises "Track too short or silent" for silence
    warnings: list[str] = []
    target_db = ref.band_db if ref is not None else style.target_db
    target = ref.loudness_lufs if ref is not None else settings.target_lufs
    if ref is not None:
        warnings.append(f"Matched tone and loudness ({target:.1f} LUFS) to the reference track")

    eq_bands = tuple(plan_eq(before, target_db, style.eq_strength))
    # the compressor's thresholds are set from the band levels AFTER the automatic EQ
    after_eq = run_stage(StreamEQ(audio.sr, audio.channels, eq_bands), audio.samples)
    comp = plan_compression(audio.replace(after_eq.astype(np.float32)), before, style)
    comp_bands = tuple(dataclasses.replace(b, ratio=style.comp_ratio, makeup_db=0.0) for b in comp)
    if before.correlation < 0.0:
        warnings.append("Mono playback may sound thin: left and right are partly out of phase")
    return TrackPlan(
        sr=audio.sr, channels=audio.channels, style=style, settings=settings, before=before,
        eq_bands=eq_bands, comp_bands=comp_bands, comp_strength=1.0 if comp[0].ratio > 1.0 else 0.0,
        deharsh_cut_db=scale_deharsh(before, style.max_deharsh_db), target_lufs=target,
        warnings=tuple(warnings))
