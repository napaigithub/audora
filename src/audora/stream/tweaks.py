"""The manual knobs ("tweaks") and how each one changes the stages. All defaults are neutral."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from audora.chain import MasterSettings
from audora.dsp.eq import EqBand
from audora.styles import Style

KNOB_RANGES: dict[str, tuple[float, float]] = {
    "eq_low_db": (-6.0, 6.0), "eq_mid_db": (-6.0, 6.0), "eq_high_db": (-6.0, 6.0),
    "presence_db": (0.0, 6.0),
    "deess_amount_db": (0.0, 10.0), "deess_freq_hz": (4000.0, 10000.0),
    "stereo_pct": (-100.0, 100.0),
    "compression_pct": (-100.0, 100.0), "character": (-1.0, 1.0), "saturation": (-1.0, 1.0),
    "loudness_lufs": (-30.0, -5.0),
}


@dataclass(frozen=True)
class Tweaks:
    eq_low_db: float = 0.0
    eq_mid_db: float = 0.0
    eq_high_db: float = 0.0
    presence_db: float = 0.0
    deess_amount_db: float = 0.0
    deess_freq_hz: float = 7000.0
    stereo_pct: float = 0.0
    compression_pct: float = 0.0
    character: float = 0.0
    saturation: float = 0.0
    loudness_lufs: float | None = None          # None = the global loudness choice

    def clamped(self) -> "Tweaks":
        values = {}
        for name, (lo, hi) in KNOB_RANGES.items():
            v = getattr(self, name)
            values[name] = v if v is None else min(max(v, lo), hi)
        return dataclasses.replace(self, **values)

    @property
    def is_default(self) -> bool:
        return self == Tweaks()


@dataclass(frozen=True)
class StageParams:
    manual_eq: tuple[EqBand, ...]               # low shelf, mid bell, high shelf, presence bell
    comp_strength: float                        # 0 (off) .. 2 (double); ratio = 1 + (style ratio - 1) * strength
    attack_scale: float
    release_scale: float
    saturation: float                           # 0 .. 1
    width: float
    deess_cut_db: float
    deess_band_hz: tuple[float, float]
    target_lufs: float


def params_for(style: Style, settings: MasterSettings, auto_comp_strength: float,
               tweaks: Tweaks, sr: int) -> StageParams:
    t = tweaks.clamped()
    manual_eq = (EqBand("lowshelf", 120.0, t.eq_low_db, 0.707),
                 EqBand("peaking", 600.0, t.eq_mid_db, 0.7),
                 EqBand("highshelf", 6000.0, t.eq_high_db, 0.707),
                 EqBand("peaking", 3200.0, t.presence_db, 0.9))
    s = t.stereo_pct / 100.0
    width = style.width + s * (2.0 - style.width) if s >= 0 else style.width * (1.0 + s)
    return StageParams(
        manual_eq=manual_eq,
        comp_strength=min(max(auto_comp_strength + t.compression_pct / 100.0, 0.0), 2.0),
        attack_scale=2.0 ** t.character,
        release_scale=2.0 ** -t.character,
        saturation=min(max(style.saturation + 0.5 * t.saturation, 0.0), 1.0),
        width=width,
        deess_cut_db=t.deess_amount_db,
        deess_band_hz=(t.deess_freq_hz / 1.5, min(t.deess_freq_hz * 1.5, 0.9 * sr / 2)),
        target_lufs=t.loudness_lufs if t.loudness_lufs is not None else settings.target_lufs,
    )


def settings_tag(style_name: str, target_lufs: float, tweaks: Tweaks) -> str:
    """File-name tag such as "_Balanced_-14LUFS"; "_custom" is added when any knob other than the
    loudness (which the name already shows) has been moved."""
    custom = not dataclasses.replace(tweaks, loudness_lufs=None).is_default
    return f"_{style_name.capitalize()}_{round(target_lufs, 1):g}LUFS" + ("_custom" if custom else "")
