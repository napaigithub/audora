import numpy as np
import pytest

import audora.stream.plan as plan
from audora.analysis import analyze
from audora.audio import save_wav
from audora.chain import MasterSettings, master
from audora.cli import main
from audora.ui.controller import AppController
from signals import fake_song, pink_noise, with_lufs


def _bright(dur=15.0, shelf_db=6.0, seed=30):
    """Pink noise with a high-frequency shelf: a reference that is much brighter than the input."""
    x = pink_noise(dur, dbfs=-12.0, seed=seed)
    spec = np.fft.rfft(x.samples, axis=0)
    freqs = np.fft.rfftfreq(x.frames, 1 / x.sr)
    spec[freqs > 4000] *= 10 ** (shelf_db / 20)
    return x.replace(np.fft.irfft(spec, x.frames, axis=0))


def test_reference_pulls_tone_toward_reference():
    song = fake_song(15.0, seed=31)
    plain = master(song)
    matched = master(song, reference=_bright())
    assert matched.after.band_db[6] > plain.after.band_db[6] + 0.5       # the 12 kHz band got brighter


def test_reference_eq_still_capped(monkeypatch):
    seen = []
    original_plan = plan.plan_eq

    def spy(analysis, target_db, strength=0.5):
        bands = original_plan(analysis, target_db, strength)
        seen.append((target_db, bands))
        return bands

    monkeypatch.setattr(plan, "plan_eq", spy)
    extreme = _bright(shelf_db=30.0)
    master(fake_song(15.0, seed=32), reference=extreme)
    target_db, bands = seen[0]
    assert target_db == analyze(extreme).band_db                           # the reference drove the EQ plan
    assert all(abs(b.gain_db) <= 3.0 for b in bands)


def test_reference_sets_loudness():
    reference = with_lufs(fake_song(15.0, seed=33), -11.0)
    result = master(fake_song(15.0, seed=34), MasterSettings(target_lufs=-14.0), reference)
    assert abs(result.after.loudness_lufs + 11.0) <= 0.3
    assert result.after.true_peak_dbtp <= -1.0 + 0.01
    assert any("reference" in w.lower() for w in result.warnings)


def test_no_reference_unchanged_behaviour():
    song = fake_song(10.0, seed=35)
    a = master(song)
    b = master(song, reference=None)
    assert np.array_equal(a.audio.samples, b.audio.samples)
    assert a.warnings == b.warnings == []


def test_reference_not_mutated_and_bad_reference_rejected():
    reference = _bright(dur=5.0)
    snapshot = reference.samples.copy()
    master(fake_song(8.0, seed=36), reference=reference)
    assert np.array_equal(reference.samples, snapshot)
    with pytest.raises(ValueError, match="[Rr]eference"):
        master(fake_song(8.0), reference=pink_noise(0.5))
    with pytest.raises(ValueError, match="[Rr]eference"):
        master(fake_song(8.0), reference=reference.replace(np.zeros_like(reference.samples)))


def test_controller_set_reference_none_clears_it(tmp_path):
    ref_path = tmp_path / "ref song.wav"
    save_wav(with_lufs(fake_song(6.0, seed=37), -11.0), ref_path)
    song = tmp_path / "song.wav"
    save_wav(fake_song(5.0, seed=38), song)
    c = AppController()
    try:
        c.add_files([song])
        c.master_all()
        assert c.items[0].after is not None
        c.set_reference(ref_path)
        assert c.reference is not None and c.reference_name == "ref song.wav"
        assert c.items[0].after is None                                   # old master is stale
        c.master_all()
        assert abs(c.items[0].after.loudness_lufs + 11.0) <= 0.3
        c.set_reference(None)
        assert c.reference is None and c.reference_name is None
        assert c.items[0].after is None
    finally:
        c.close()


def test_controller_rejects_bad_reference_and_keeps_the_old_one(tmp_path):
    good = tmp_path / "ref.wav"
    save_wav(fake_song(5.0), good)
    bad = tmp_path / "bad.wav"
    bad.write_text("nope")
    c = AppController()
    try:
        c.set_reference(good)
        with pytest.raises(ValueError, match="bad.wav"):
            c.set_reference(bad)
        assert c.reference_name == "ref.wav"
    finally:
        c.close()


def test_cli_reference_flag(tmp_path, capsys):
    ref_path = tmp_path / "ref.wav"
    save_wav(with_lufs(fake_song(6.0, seed=39), -11.0), ref_path)
    src = tmp_path / "a.wav"
    save_wav(fake_song(5.0, seed=40), src)
    assert main(["master", str(src), "--out", str(tmp_path / "out"), "--reference", str(ref_path)]) == 0
    assert "-11.0 LUFS" in capsys.readouterr().out
