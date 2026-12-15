import math
from types import SimpleNamespace

import numpy as np
import pytest

from audora.dsp.dynamics import (BACKOFF_CREST_DB, BandComp, compress,
                                 multiband_compress, plan_compression)
from signals import make_analysis, pink_noise, sine

STYLE = SimpleNamespace(comp_ratio=1.8)


def _peak_db(a, start=0):
    return 20 * math.log10(np.max(np.abs(a.samples[start:])))


def _rms_db(a):
    return 20 * math.log10(np.sqrt(np.mean(a.samples.astype(np.float64) ** 2)))


def test_static_compression_curve():
    x = sine(1000, 3.0, dbfs=-10.0)
    y = compress(x, BandComp(threshold_db=-20.0, ratio=4.0, attack_ms=5.0, release_ms=100.0))
    assert abs(_peak_db(y, start=2 * 44100) + 17.5) < 0.3


def test_below_threshold_untouched():
    x = sine(1000, 3.0, dbfs=-30.0)
    y = compress(x, BandComp(-20.0, 4.0, 5.0, 100.0))
    assert np.max(np.abs(y.samples - x.samples)) < 1e-4


def test_makeup_gain_applied():
    x = sine(1000, 2.0, dbfs=-30.0)
    y = compress(x, BandComp(-20.0, 4.0, 5.0, 100.0, makeup_db=6.0))
    assert abs(_peak_db(y, 44100) - _peak_db(x, 44100) - 6.0) < 0.1


@pytest.mark.parametrize("channels", [1, 2])
def test_shape_preserved_mono_and_stereo(channels):
    x = pink_noise(2.0, channels=channels, dbfs=-6.0)
    comp = BandComp(-20.0, 3.0, 10.0, 100.0)
    assert compress(x, comp).samples.shape == x.samples.shape
    y = multiband_compress(x, (200.0, 3000.0), [comp, comp, comp])
    assert y.samples.shape == x.samples.shape and y.sr == x.sr


def test_multiband_ratio_one_preserves_level():
    x = pink_noise(5.0, dbfs=-12.0, seed=7)
    flat = BandComp(-30.0, 1.0, 10.0, 100.0)
    y = multiband_compress(x, (200.0, 3000.0), [flat, flat, flat])
    assert abs(_rms_db(y) - _rms_db(x)) < 0.1


def test_multiband_wrong_band_count_raises():
    with pytest.raises(ValueError):
        multiband_compress(pink_noise(1.0), (200.0, 3000.0), [BandComp(-20, 2, 10, 100)])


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
