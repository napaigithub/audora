import pytest

from audora.chain import MasterSettings
from audora.dsp.eq import EqBand
from audora.stream.tweaks import KNOB_RANGES, StageParams, Tweaks, params_for, settings_tag
from audora.styles import STYLES

BAL = STYLES["balanced"]


def _p(tweaks=Tweaks(), auto=1.0, sr=44100, settings=MasterSettings()):
    return params_for(BAL, settings, auto, tweaks, sr)


def test_knob_ranges_cover_every_tweak_field_with_the_documented_limits():
    assert set(KNOB_RANGES) == set(Tweaks.__dataclass_fields__)
    assert KNOB_RANGES["eq_low_db"] == (-6.0, 6.0) and KNOB_RANGES["presence_db"] == (0.0, 6.0)
    assert KNOB_RANGES["deess_freq_hz"] == (4000.0, 10000.0) and KNOB_RANGES["loudness_lufs"] == (-30.0, -5.0)


def test_defaults_are_neutral():
    assert Tweaks().is_default
    assert not Tweaks(eq_mid_db=1.0).is_default and not Tweaks(loudness_lufs=-11.0).is_default


def test_clamped_limits_each_field():
    t = Tweaks(eq_low_db=99, deess_freq_hz=1, stereo_pct=-500, loudness_lufs=0.0).clamped()
    assert t == Tweaks(eq_low_db=6, deess_freq_hz=4000, stereo_pct=-100, loudness_lufs=-5.0)
    assert Tweaks().clamped() == Tweaks() and Tweaks().clamped().loudness_lufs is None


def test_default_params_equal_the_style():
    p = _p()
    assert isinstance(p, StageParams)
    assert (p.width, p.saturation, p.comp_strength, p.attack_scale, p.release_scale) == (1.05, 0.25, 1.0, 1.0, 1.0)
    assert p.deess_cut_db == 0.0 and p.target_lufs == -14.0
    assert all(b.gain_db == 0.0 for b in p.manual_eq)


def test_stereo_mapping():
    assert _p(Tweaks(stereo_pct=100)).width == pytest.approx(2.0)
    assert _p(Tweaks(stereo_pct=-100)).width == pytest.approx(0.0)
    assert _p(Tweaks(stereo_pct=50)).width == pytest.approx(1.525)


def test_compression_mapping():
    assert _p(Tweaks(compression_pct=-100)).comp_strength == 0.0
    assert _p(Tweaks(compression_pct=100)).comp_strength == 2.0
    assert 1 + (BAL.comp_ratio - 1) * 2.0 == pytest.approx(2.6)
    assert _p(Tweaks(compression_pct=100), auto=0.0).comp_strength == 1.0
    assert _p(Tweaks(compression_pct=-100), auto=0.0).comp_strength == 0.0


def test_character_and_saturation_mapping():
    p = _p(Tweaks(character=1.0, saturation=1.0))
    assert (p.attack_scale, p.release_scale, p.saturation) == (2.0, 0.5, 0.75)
    assert _p(Tweaks(saturation=-1.0)).saturation == 0.0


def test_manual_eq_bands():
    p = _p(Tweaks(eq_low_db=6.0, eq_mid_db=-2.0, eq_high_db=3.0, presence_db=4.0))
    assert p.manual_eq == (EqBand("lowshelf", 120.0, 6.0, 0.707), EqBand("peaking", 600.0, -2.0, 0.7),
                           EqBand("highshelf", 6000.0, 3.0, 0.707), EqBand("peaking", 3200.0, 4.0, 0.9))


def test_deesser_band_and_loudness_override():
    p = _p(Tweaks(deess_amount_db=5.0, deess_freq_hz=6000.0))
    assert p.deess_cut_db == 5.0 and p.deess_band_hz == (4000.0, 9000.0)
    assert _p(Tweaks(deess_freq_hz=10000.0), sr=32000).deess_band_hz == (10000.0 / 1.5, 14400.0)
    assert _p(Tweaks(loudness_lufs=-11.0)).target_lufs == -11.0
    assert _p(settings=MasterSettings(target_lufs=-9.0)).target_lufs == -9.0


def test_settings_tag():
    assert settings_tag("balanced", -14.0, Tweaks()) == "_Balanced_-14LUFS"
    assert settings_tag("balanced", -14.0, Tweaks(presence_db=2.0)) == "_Balanced_-14LUFS_custom"
    assert settings_tag("open", -9.5, Tweaks()) == "_Open_-9.5LUFS"
    assert settings_tag("warm", -11.0, Tweaks(loudness_lufs=-11.0)) == "_Warm_-11LUFS"     # only the target changed
