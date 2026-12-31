import dataclasses
from pathlib import Path

import numpy as np
import pytest

from audora.audio import load_audio, save_wav
from audora.loudness import integrated_lufs
from audora.stream.tweaks import Tweaks
from audora.ui.controller import AppController, TrackItem
from signals import fake_song, with_lufs


@pytest.fixture
def files(tmp_path):
    good = tmp_path / "good song.wav"
    save_wav(fake_song(3.0, seed=1), good)
    bad = tmp_path / "bad.wav"
    bad.write_text("not audio")
    return good, bad


@pytest.fixture
def controller():
    c = AppController()
    yield c
    c.close()


def test_controller_adds_good_and_bad_files(controller, files):
    good, bad = files
    controller.add_files([good, bad])
    assert len(controller.items) == 2 and all(isinstance(i, TrackItem) for i in controller.items)
    assert controller.items[0].analysis is not None and controller.items[0].error is None
    assert controller.items[1].error and "bad.wav" in controller.items[1].error
    assert controller.items[1].analysis is None
    assert controller.reference is None


def test_settings_changes_and_validation(controller):
    controller.set_style("open")
    controller.set_target(-11.0)
    assert (controller.settings.style, controller.settings.target_lufs) == ("open", -11.0)
    with pytest.raises(ValueError):
        controller.set_style("nope")


def test_controller_master_and_export(controller, files, tmp_path):
    good, bad = files
    controller.add_files([good, bad])
    progress = []
    controller.master_all(lambda done, total: progress.append((done, total)))
    assert progress == [(1, 1)]                                   # only the good file needs work
    assert controller.items[0].after is not None and controller.items[1].after is None
    out_dir = tmp_path / "exports"
    written = controller.export(None, out_dir, "wav")
    assert [p.name for p in written] == ["good song_audora_Balanced_-14LUFS.wav"]
    assert abs(integrated_lufs(load_audio(written[0])) + 14.0) <= 0.3
    assert not list(out_dir.glob("bad*"))


def test_changing_settings_discards_stale_results(controller, files):
    good, _ = files
    controller.add_files([good])
    controller.master_all()
    assert controller.items[0].after is not None
    controller.set_target(-11.0)
    assert controller.items[0].after is None
    controller.master_all()
    assert abs(controller.items[0].after.loudness_lufs + 11.0) <= 0.3


def test_export_before_mastering(controller, files, tmp_path):
    good, _ = files
    controller.add_files([good])
    assert controller.export(None, tmp_path / "out", "wav") == []
    with pytest.raises(ValueError, match="not been mastered"):
        controller.export(0, tmp_path / "out", "wav")


def test_default_export_folder_is_next_to_the_source(controller, files):
    good, _ = files
    controller.add_files([good])
    controller.master_all()
    written = controller.export(0, None, "wav")
    assert written[0].parent == good.parent and written[0].name == "good song_audora_Balanced_-14LUFS.wav"


def test_close_removes_the_spill_folder(files):
    c = AppController()
    c.add_files([files[0]])
    c.master_all()
    spill = c.spill_dir
    assert spill.exists()
    c.close()
    assert not spill.exists()


def _two_mastered(controller, tmp_path):
    paths = []
    for i, name in enumerate(("one.wav", "two.wav")):
        path = tmp_path / name
        save_wav(fake_song(3.0, seed=10 + i), path)
        paths.append(path)
    controller.add_files(paths)
    controller.master_all()
    return paths


def test_export_continues_after_a_failure_and_leaves_no_partial_file(controller, tmp_path, monkeypatch):
    import audora.ui.controller as ctl
    _two_mastered(controller, tmp_path)
    calls = []

    def flaky_mp3(audio, path):
        calls.append(path)
        Path(path).write_bytes(b"")                       # opening the file creates it, then it fails
        if len(calls) == 1:
            raise RuntimeError("encoder exploded")
        Path(path).write_bytes(b"ok")

    monkeypatch.setattr(ctl, "save_mp3", flaky_mp3)
    written = controller.export(None, tmp_path / "out", "mp3")
    assert [p.name for p in written] == ["two_audora_Balanced_-14LUFS.mp3"]
    assert len(controller.export_failures) == 1 and "one.wav" in controller.export_failures[0]
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["two_audora_Balanced_-14LUFS.mp3"]


def test_settings_changed_during_mastering_discards_the_stale_run(controller, tmp_path, monkeypatch):
    import audora.ui.controller as ctl
    paths = []
    for i in range(2):
        path = tmp_path / f"s{i}.wav"
        save_wav(fake_song(3.0, seed=20 + i), path)
        paths.append(path)
    controller.add_files(paths)
    real_master, seen_styles = ctl.master, []

    def master_and_change(audio, settings, reference=None, **kwargs):
        seen_styles.append(settings.style)
        if len(seen_styles) == 1:
            controller.set_style("warm")                  # the user clicks while track 1 is being mastered
        return real_master(audio, settings, reference, **kwargs)

    monkeypatch.setattr(ctl, "master", master_and_change)
    controller.master_all()
    assert all(item.mastered_path is None and item.after is None for item in controller.items)
    assert not [p for p in controller.spill_dir.glob("*.wav")]          # no orphaned masters on disk
    assert controller.settings.style == "warm"


def test_cancel_stops_after_the_current_track(controller, tmp_path):
    paths = []
    for i in range(3):
        path = tmp_path / f"c{i}.wav"
        save_wav(fake_song(3.0, seed=30 + i), path)
        paths.append(path)
    controller.add_files(paths)
    controller.master_all(lambda done, total: controller.cancel())
    assert controller.items[0].mastered_path is not None
    assert controller.items[1].mastered_path is None and controller.items[2].mastered_path is None
    controller.master_all()                                 # a later run starts fresh and finishes the rest
    assert all(item.mastered_path is not None for item in controller.items)


def test_add_files_reports_progress(controller, files):
    calls = []
    controller.add_files(list(files), lambda done, total: calls.append((done, total)))
    assert calls == [(1, 2), (2, 2)]


def _two_tracks(controller, tmp_path):
    paths = []
    for i in range(2):
        path = tmp_path / f"t{i}.wav"
        save_wav(fake_song(3.0, seed=40 + i), path)
        paths.append(path)
    controller.add_files(paths)
    return paths


def test_reset_is_undoable(controller, files):
    good, _ = files
    controller.add_files([good])
    controller.set_tweaks(0, Tweaks(presence_db=3.0))
    assert controller.reset_tweaks(0) == Tweaks() and controller.items[0].tweaks == Tweaks()
    assert controller.undo(0) == Tweaks(presence_db=3.0) and controller.items[0].tweaks == Tweaks(presence_db=3.0)
    assert controller.redo(0) == Tweaks()


def test_a_drag_is_one_undo_step(controller, files):
    good, _ = files
    controller.add_files([good])
    controller.begin_gesture(0)
    for i in range(10):
        controller.set_tweaks(0, Tweaks(eq_high_db=i * 0.5))
    controller.end_gesture(0)
    assert controller.items[0].tweaks == Tweaks(eq_high_db=4.5)
    assert controller.undo(0) == Tweaks()


def test_tweaks_are_per_track_and_only_drop_that_tracks_master(controller, tmp_path):
    _two_tracks(controller, tmp_path)
    controller.master_all()
    assert all(i.mastered_path is not None for i in controller.items)
    controller.set_tweaks(0, Tweaks(presence_db=2.0))
    assert controller.items[0].mastered_path is None and controller.items[0].after is None
    assert controller.items[1].mastered_path is not None and controller.items[1].tweaks == Tweaks()


def test_set_tweaks_clamps_out_of_range_values(controller, files):
    good, _ = files
    controller.add_files([good])
    controller.set_tweaks(0, Tweaks(eq_low_db=99.0, deess_freq_hz=1.0))
    assert controller.items[0].tweaks == Tweaks(eq_low_db=6.0, deess_freq_hz=4000.0)


def test_tweak_change_during_mastering_drops_the_in_flight_result(controller, tmp_path, monkeypatch):
    import audora.ui.controller as ctl
    _two_tracks(controller, tmp_path)
    real_master, calls = ctl.master, []

    def master_and_tweak(audio, settings, reference=None, *a, **k):
        calls.append(1)
        if len(calls) == 1:
            controller.set_tweaks(1, Tweaks(presence_db=2.0))        # the user turns a knob mid-run
        return real_master(audio, settings, reference)

    monkeypatch.setattr(ctl, "master", master_and_tweak)
    controller.master_all()
    assert all(i.mastered_path is None for i in controller.items)
    assert not list(controller.spill_dir.glob("*.wav"))


def test_prepare_is_cached_and_cleared_by_a_style_change(controller, files):
    good, _ = files
    controller.add_files([good])
    first = controller.prepare(0)
    assert controller.prepare(0) is first
    controller.set_style("open")
    assert controller.items[0].prepared is None
    second = controller.prepare(0)
    assert second is not first and second.plan.style.name == "open"


def test_prepare_follows_the_tracks_own_tweaks(controller, files):
    good, _ = files
    controller.add_files([good])
    controller.prepare(0)
    controller.set_tweaks(0, Tweaks(presence_db=2.0))
    assert controller.prepare(0).tweaks == Tweaks(presence_db=2.0)


def test_refresh_uses_the_new_tweaks(controller, files):
    good, _ = files
    controller.add_files([good])
    base = controller.prepare(0)
    louder = controller.refresh(0, Tweaks(loudness_lufs=-11.0))
    assert abs((louder.gain_db - base.gain_db) - 3.0) < 1.0           # about 3 dB; the limiter makes it inexact
    assert louder.tweaks == Tweaks(loudness_lufs=-11.0)


def test_export_name_marks_custom_tweaks_and_each_tracks_own_target(controller, tmp_path):
    paths = []
    for i in range(2):
        path = tmp_path / f"n{i}.wav"
        save_wav(fake_song(3.0, seed=50 + i), path)
        paths.append(path)
    controller.add_files(paths)
    controller.set_tweaks(0, Tweaks(presence_db=2.0))
    controller.set_tweaks(1, Tweaks(loudness_lufs=-11.0))
    controller.master_all()
    names = sorted(p.name for p in controller.export(None, tmp_path / "out", "wav"))
    assert names == ["n0_audora_Balanced_-14LUFS_custom.wav", "n1_audora_Balanced_-11LUFS.wav"]


def test_each_tracks_knobs_change_its_master(controller, tmp_path):
    path = tmp_path / "k.wav"
    save_wav(fake_song(3.0, seed=60), path)
    controller.add_files([path])
    controller.master_all()
    plain = load_audio(controller.items[0].mastered_path).samples.copy()
    controller.set_tweaks(0, Tweaks(presence_db=4.0, stereo_pct=60.0))
    controller.master_all()
    assert not np.allclose(load_audio(controller.items[0].mastered_path).samples, plain)


def test_a_refresh_that_finishes_after_the_style_changed_is_dropped(controller, files, monkeypatch):
    """Review finding: a late background refresh wrote a plan for the OLD style back, and the next Play used it."""
    import audora.ui.controller as module
    good, _ = files
    controller.add_files([good])
    controller.prepare(0)
    real = module.refresh_prepared

    def slow_refresh(*args, **kwargs):
        result = real(*args, **kwargs)
        controller.set_style("warm")                         # the style changes while the refresh is still running
        controller.set_target(-9.0)
        return result

    monkeypatch.setattr(module, "refresh_prepared", slow_refresh)
    with pytest.raises(module.StaleSettings):
        controller.refresh(0, Tweaks(presence_db=1.0))
    monkeypatch.setattr(module, "refresh_prepared", real)
    plan = controller.prepare(0).plan
    assert plan.settings.style == "warm" and plan.settings.target_lufs == -9.0


def test_prepare_replans_when_the_settings_no_longer_match_the_cache(controller, files):
    good, _ = files
    controller.add_files([good])
    controller.prepare(0)
    controller.settings = dataclasses.replace(controller.settings, style="open")      # without going through set_style
    assert controller.prepare(0).plan.settings.style == "open"


def test_a_reference_loudness_is_rounded_in_the_export_name(controller, files, tmp_path):
    good, _ = files
    controller.add_files([good])
    controller.reference = with_lufs(fake_song(3.0, seed=9), -13.4728)
    assert "." not in controller._tag_for(controller.items[0]).split("_", 3)[-1] or "13.5" in controller._tag_for(controller.items[0])
    assert "13.4728" not in controller._tag_for(controller.items[0])
