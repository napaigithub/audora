from pathlib import Path

import pytest

from audora.audio import load_audio, save_wav
from audora.loudness import integrated_lufs
from audora.ui.controller import AppController, TrackItem
from signals import fake_song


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
    assert [p.name for p in written] == ["good song_audora.wav"]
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
    assert written[0].parent == good.parent and written[0].name == "good song_audora.wav"


def test_preview_pair_is_loudness_matched(controller, files):
    good, _ = files
    controller.add_files([good])
    controller.master_all()
    original, mastered = controller.preview_pair(0)
    assert abs(integrated_lufs(original) - integrated_lufs(mastered)) < 0.1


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
    assert [p.name for p in written] == ["two_audora.mp3"]
    assert len(controller.export_failures) == 1 and "one.wav" in controller.export_failures[0]
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["two_audora.mp3"]


def test_settings_changed_during_mastering_discards_the_stale_run(controller, tmp_path, monkeypatch):
    import audora.ui.controller as ctl
    paths = []
    for i in range(2):
        path = tmp_path / f"s{i}.wav"
        save_wav(fake_song(3.0, seed=20 + i), path)
        paths.append(path)
    controller.add_files(paths)
    real_master, seen_styles = ctl.master, []

    def master_and_change(audio, settings, reference=None):
        seen_styles.append(settings.style)
        if len(seen_styles) == 1:
            controller.set_style("warm")                  # the user clicks while track 1 is being mastered
        return real_master(audio, settings, reference)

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
