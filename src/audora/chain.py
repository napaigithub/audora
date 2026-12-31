"""Mastering settings and results, and `master`, the one-call entry point (it runs the streaming engine)."""
from __future__ import annotations

from dataclasses import dataclass, field

from audora.analysis import Analysis, analyze
from audora.audio import MAX_SAMPLE_RATE, MIN_SAMPLE_RATE, Audio

MIN_DURATION_S = 1.0


@dataclass(frozen=True)
class MasterSettings:
    style: str = "balanced"
    target_lufs: float = -14.0
    ceiling_dbtp: float = -1.0


@dataclass(frozen=True)
class MasterResult:
    audio: Audio
    before: Analysis
    after: Analysis
    warnings: list[str] = field(default_factory=list)


def _analyze_reference(reference: Audio) -> Analysis:
    if not MIN_SAMPLE_RATE <= reference.sr <= MAX_SAMPLE_RATE:
        raise ValueError(f"Reference track sample rate {reference.sr} Hz is outside "
                         f"{MIN_SAMPLE_RATE}-{MAX_SAMPLE_RATE} Hz")
    if reference.duration_s < MIN_DURATION_S:
        raise ValueError("Reference track too short or silent")
    try:
        return analyze(reference)
    except ValueError:
        raise ValueError("Reference track too short or silent") from None


def master(audio: Audio, settings: MasterSettings = MasterSettings(),
           reference: Audio | None = None, tweaks=None) -> MasterResult:
    """Master a whole track: the same streaming engine the live player uses, run as fast as it can."""
    from audora.stream.render import render_to_target       # imported here: the stream package imports this module
    from audora.stream.tweaks import Tweaks
    return render_to_target(audio, settings, Tweaks() if tweaks is None else tweaks, reference)
