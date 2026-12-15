"""The mastering chain: measure, shape, bring to the loudness target, limit."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from audora.analysis import Analysis, analyze
from audora.audio import MAX_SAMPLE_RATE, MIN_SAMPLE_RATE, Audio
from audora.dsp.dynamics import CROSSOVERS_HZ, multiband_compress, plan_compression
from audora.dsp.eq import apply_bands, highpass_dc, plan_eq
from audora.dsp.highs import scale_deharsh, tame_highs
from audora.dsp.limiter import limit_true_peak
from audora.dsp.saturation import saturate
from audora.dsp.stereo import adjust_stereo
from audora.loudness import integrated_lufs
from audora.styles import STYLES

MIN_DURATION_S = 1.0
LOUDNESS_ACCEPT_LU = 0.1         # stop iterating once this close (the contract is +-0.3 LU)
MAX_PASSES = 3
HEAVY_LIMITING_DB = 6.0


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
           reference: Audio | None = None) -> MasterResult:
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

    # with a reference, its tonal balance and loudness replace the style curve and the target
    target_db = ref.band_db if ref is not None else style.target_db
    target = ref.loudness_lufs if ref is not None else settings.target_lufs
    if ref is not None:
        warnings.append(f"Matched tone and loudness ({target:.1f} LUFS) to the reference track")

    x = highpass_dc(audio)
    x = apply_bands(x, plan_eq(before, target_db, style.eq_strength))
    x = multiband_compress(x, CROSSOVERS_HZ, plan_compression(x, before, style))
    x = tame_highs(x, scale_deharsh(before, style.max_deharsh_db))
    x = saturate(x, style.saturation)
    x = adjust_stereo(x, style.width)

    gain_db = target - integrated_lufs(x)
    out, reduction, error = x, 0.0, float("inf")
    for _ in range(MAX_PASSES):
        boosted = x.replace(x.samples * np.float32(10.0 ** (gain_db / 20.0)))
        out, reduction = limit_true_peak(boosted, settings.ceiling_dbtp)
        error = target - integrated_lufs(out)
        if abs(error) <= LOUDNESS_ACCEPT_LU:
            break
        gain_db += error
    if reduction > HEAVY_LIMITING_DB:
        warnings.append(f"Target {target:g} LUFS needs heavy limiting; dynamics will be reduced")
    if abs(error) > 0.3:
        warnings.append(f"Target {target:g} LUFS is not reachable under the "
                        f"{settings.ceiling_dbtp:g} dBTP ceiling; got {target - error:.1f} LUFS")
    if before.correlation < 0.0:
        warnings.append("Mono playback may sound thin: left and right are partly out of phase")

    if not np.isfinite(out.samples).all():
        raise RuntimeError("Mastering produced invalid audio (NaN or infinity); nothing was written")
    return MasterResult(audio=out, before=before, after=analyze(out), warnings=warnings)
