import math

import numpy as np
import pytest
from scipy.signal import sosfreqz

from audora.dsp.eq import EQ_LIMIT_DB, plan_eq
from audora.dsp.filters import design_biquad
from signals import make_analysis, pink_noise, sine

TARGET = (3.0, 3.0, 1.0, 0.0, -1.0, -3.0, -6.0)


def _gain_db(sos, freq, sr):
    _, h = sosfreqz(sos, worN=[freq], fs=sr)
    return 20 * math.log10(abs(h[0]))


def test_peaking_gain():
    sos = design_biquad("peaking", 1000, 48000, gain_db=3.0, q=1.0)
    assert sos.shape == (1, 6)
    assert abs(_gain_db(sos, 1000, 48000) - 3.0) < 0.05


def test_highpass_corner():
    sos = design_biquad("highpass", 25, 44100)
    assert abs(_gain_db(sos, 25, 44100) + 3.0) < 0.5
    assert abs(_gain_db(sos, 1000, 44100)) < 0.1


def test_shelves_reach_their_gain_far_from_corner():
    low = design_biquad("lowshelf", 200, 44100, gain_db=4.0)
    high = design_biquad("highshelf", 4000, 44100, gain_db=-4.0)
    assert abs(_gain_db(low, 20, 44100) - 4.0) < 0.2
    assert abs(_gain_db(high, 16000, 44100) + 4.0) < 0.2


def test_unknown_filter_kind_raises():
    with pytest.raises(ValueError):
        design_biquad("bandstop", 1000, 44100)


def test_plan_eq_never_exceeds_limit():
    dull = make_analysis(band_db=(0.0, 0.0, 0.0, 0.0, -10.0, -20.0, -30.0))
    bands = plan_eq(dull, TARGET, strength=1.0)
    assert len(bands) == 7
    assert [b.kind for b in bands] == ["lowshelf"] + ["peaking"] * 5 + ["highshelf"]
    assert all(abs(b.gain_db) <= EQ_LIMIT_DB for b in bands)
    assert max(abs(b.gain_db) for b in bands) == EQ_LIMIT_DB      # the cap actually engaged


def test_plan_eq_flat_when_matching_target():
    bands = plan_eq(make_analysis(band_db=TARGET), TARGET)
    assert all(abs(b.gain_db) < 0.01 for b in bands)


def test_plan_eq_skips_bands_above_cutoff():
    dull = make_analysis(band_db=(0.0, 0.0, 0.0, 0.0, -10.0, -20.0, -30.0), bandwidth_hz=10000.0)
    bands = plan_eq(dull, TARGET)
    assert bands[6].f0 == 12000 and bands[6].gain_db == 0.0
    assert bands[5].f0 == 6000 and bands[5].gain_db != 0.0
