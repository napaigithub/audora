"""The planning helpers that decide what the stream stages do (the stages have their own tests)."""
from types import SimpleNamespace

from audora.dsp.dynamics import BACKOFF_CREST_DB, plan_compression
from audora.dsp.highs import HARSH_FLOOR_DB, HARSH_FULL_DB, scale_deharsh
from signals import make_analysis, pink_noise, sine

STYLE = SimpleNamespace(comp_ratio=1.8)


def test_plan_backs_off_when_already_limited():
    audio = pink_noise(5.0, dbfs=-12.0)
    squashed = plan_compression(audio, make_analysis(crest_db=BACKOFF_CREST_DB - 3.0), STYLE)
    assert len(squashed) == 3
    assert all(b.ratio == 1.0 and b.makeup_db == 0.0 for b in squashed)
    dynamic = plan_compression(audio, make_analysis(crest_db=14.0), STYLE)
    assert all(b.ratio == STYLE.comp_ratio for b in dynamic)


def test_plan_threshold_is_band_rms_plus_3db():
    x = sine(50, 4.0, dbfs=-20.0)                       # well inside the low band (LR4 loss ~0.03 dB)
    low = plan_compression(x, make_analysis(crest_db=14.0), STYLE)[0]
    assert abs(low.threshold_db - (-23.01 + 3.0)) < 0.2
    assert (low.attack_ms, low.release_ms) == (30.0, 200.0)


def test_scale_deharsh_mapping():
    mid = (HARSH_FLOOR_DB + HARSH_FULL_DB) / 2
    assert scale_deharsh(make_analysis(harshness_db=HARSH_FLOOR_DB - 2), 4.0) == 0.0
    assert scale_deharsh(make_analysis(harshness_db=HARSH_FULL_DB), 4.0) == 4.0
    assert scale_deharsh(make_analysis(harshness_db=HARSH_FULL_DB + 5), 4.0) == 4.0
    assert abs(scale_deharsh(make_analysis(harshness_db=mid), 4.0) - 2.0) < 1e-9
