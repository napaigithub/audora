import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from audora.audio import save_wav
from audora.play.output import FakeOutput
from audora.stream.tweaks import Tweaks
from audora.ui.controller import AppController
from audora.ui.main_window import MainWindow
from signals import fake_song


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _settle(qapp, window):
    """Wait for the window's background job and deliver its 'finished' signal."""
    if window.worker_thread is not None:
        window.worker_thread.wait(60000)
    qapp.processEvents()


def _pump(qapp, seconds=5.0, until=None):
    """Let the window's timers and background threads run; True once `until()` holds."""
    deadline = time.time() + seconds
    while time.time() < deadline:
        qapp.processEvents()
        if until is not None and until():
            return True
        time.sleep(0.01)
    return until() if until is not None else True


def _fake_factory(sr, channels):
    return FakeOutput(sr, channels), None


def _track(tmp_path, seconds=6.0, name="live.wav"):
    path = tmp_path / name
    save_wav(fake_song(seconds, seed=21), path)
    return path


@pytest.fixture
def live(qapp, tmp_path):
    w = MainWindow(AppController(), output_factory=_fake_factory)
    w.add_paths([_track(tmp_path)])
    _settle(qapp, w)
    yield w
    w.close()


@pytest.fixture
def window(qapp):
    w = MainWindow(AppController())
    yield w
    w.close()
    w.controller.close()


def test_main_window_builds_offscreen(window):
    assert set(window.style_buttons) == {"Warm", "Balanced", "Open"}
    assert window.style_buttons["Balanced"].isChecked()
    assert not window.style_buttons["Warm"].isChecked()
    assert window.windowTitle() == "AUDORA"


def test_target_presets_drive_the_controller(window):
    window.target_combo.setCurrentIndex(1)
    assert window.controller.settings.target_lufs == -11.0
    window.style_buttons["Open"].click()
    assert window.controller.settings.style == "open"
    window.target_combo.setCurrentIndex(window.target_combo.count() - 1)      # Custom
    window.custom_target.setValue(-12.5)
    assert window.controller.settings.target_lufs == -12.5


def test_adding_files_master_and_export(qapp, window, tmp_path):
    good = tmp_path / "song.wav"
    save_wav(fake_song(3.0), good)
    bad = tmp_path / "bad.wav"
    bad.write_text("x")
    window.add_paths([good, bad])
    _settle(qapp, window)
    assert window.track_list.count() == 2
    assert "bad.wav" in window.track_list.item(1).text()

    window.start_mastering()
    window.worker_thread.wait(60000)
    qapp.processEvents()
    assert "->" in window.track_list.item(0).text() or "→" in window.track_list.item(0).text()
    window.track_list.setCurrentRow(0)
    assert "After" in window.readout.text()

    written = window.export("wav", tmp_path / "out")
    assert [p.name for p in written] == ["song_audora_Balanced_-14LUFS.wav"]


def test_there_are_no_reference_controls(window):
    assert not hasattr(window, "reference_button") and not hasattr(window, "reference_label")


def test_exactly_one_style_is_selected(window):
    for chosen in ("Warm", "Open", "Balanced", "Warm"):
        window.style_buttons[chosen].click()
        assert [n for n, b in window.style_buttons.items() if b.isChecked()] == [chosen]
        window.style_buttons[chosen].click()                    # clicking it again must not untick it
        assert window.style_buttons[chosen].isChecked()


def test_save_preset_then_apply_it_restores_style_loudness_and_knobs(qapp, window, tmp_path):
    window.presets_dir = tmp_path / "presets"
    window.add_paths([_track(tmp_path)])
    _settle(qapp, window)
    window.style_buttons["Warm"].click()
    window.target_combo.setCurrentIndex(1)                      # Louder
    window.controller.set_tweaks(0, Tweaks(presence_db=2.0, eq_low_db=-1.0))
    window.save_preset_as("Night")
    window.style_buttons["Open"].click()
    window.target_combo.setCurrentIndex(0)
    window.controller.set_tweaks(0, Tweaks())
    window.preset_combo.setCurrentIndex(window.preset_combo.findText("Night"))
    window.preset_combo.activated.emit(window.preset_combo.currentIndex())
    assert window.style_buttons["Warm"].isChecked() and window.controller.settings.style == "warm"
    assert window.controller.settings.target_lufs == -11.0 and window.target_combo.currentIndex() == 1
    assert window.controller.items[0].tweaks == Tweaks(presence_db=2.0, eq_low_db=-1.0)
    assert window.panel.knob("presence_db").value() == 2.0


def test_a_custom_loudness_preset_fills_the_custom_box(qapp, window, tmp_path):
    window.presets_dir = tmp_path / "presets"
    window.target_combo.setCurrentIndex(window.target_combo.count() - 1)
    window.custom_target.setValue(-12.5)
    window.save_preset_as("Custom one")
    window.target_combo.setCurrentIndex(0)
    window.preset_combo.setCurrentIndex(window.preset_combo.findText("Custom one"))
    window.preset_combo.activated.emit(window.preset_combo.currentIndex())
    assert window.controller.settings.target_lufs == -12.5
    assert window.custom_target.value() == -12.5 and window.custom_target.isEnabled()


def test_controls_are_locked_while_a_job_runs(qapp, window, tmp_path):
    good = tmp_path / "song.wav"
    save_wav(fake_song(3.0), good)
    window.add_paths([good])
    locked = [window.style_buttons["Warm"], window.target_combo, window.preset_combo, window.save_preset_button,
              window.master_button, window.export_wav_button, window.export_mp3_button, window.play_button]
    assert not any(w.isEnabled() for w in locked)            # adding (analysis) is itself a running job
    _settle(qapp, window)
    assert window.style_buttons["Warm"].isEnabled() and window.target_combo.isEnabled()
    window.start_mastering()
    assert not window.style_buttons["Warm"].isEnabled() and not window.master_button.isEnabled()
    _settle(qapp, window)
    assert window.style_buttons["Warm"].isEnabled() and window.master_button.isEnabled()


def test_closing_while_mastering_does_not_crash(tmp_path):
    import subprocess, sys, textwrap
    song = tmp_path / "long.wav"
    save_wav(fake_song(40.0), song)
    script = textwrap.dedent(f"""
        import os, sys
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        from audora.ui.controller import AppController
        from audora.ui.main_window import MainWindow
        app = QApplication([])
        window = MainWindow(AppController())
        window.controller.add_files([r"{song}"])
        window.start_mastering()
        window.close()
        print("closed cleanly")
    """)
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=180)
    assert run.returncode == 0, run.stderr[-400:]
    assert "closed cleanly" in run.stdout


def test_play_prepares_then_plays(qapp, live):
    live.play_current()
    _settle(qapp, live)
    assert live.player is not None and live.player.state == "playing"
    assert live.panel.bypass_button.isEnabled()


def test_controls_locked_while_preparing_and_released_after(qapp, live):
    live.play_current()
    assert not live.panel.isEnabled() and not live.play_button.isEnabled()
    _settle(qapp, live)
    assert live.panel.isEnabled() and live.play_button.isEnabled()


def test_no_audio_device_keeps_export_working(qapp, tmp_path):
    w = MainWindow(AppController(), output_factory=lambda sr, ch: (None, "No audio output device was found"))
    try:
        w.add_paths([_track(tmp_path)])
        _settle(qapp, w)
        w.play_current()
        _settle(qapp, w)
        assert "No audio output device was found" in w.audio_message.text()
        assert w.player is None and not w.play_button.isEnabled()
        w.start_mastering()
        _settle(qapp, w)
        assert len(w.export("wav", tmp_path / "out")) == 1
    finally:
        w.close()


def test_a_knob_reaches_the_player_and_the_controller(qapp, live):
    live.play_current()
    _settle(qapp, live)
    seen = []
    original = live.player.set_tweaks
    live.player.set_tweaks = lambda t, prepared=None: (seen.append((t, prepared)), original(t, prepared))[1]
    live.panel.knob("presence_db").emit_value(2.0)
    assert seen[0][0].presence_db == 2.0 and seen[0][1] is None
    assert live.controller.items[0].tweaks.presence_db == 2.0


def test_knobs_change_the_track_even_when_nothing_is_playing(live):
    live.panel.knob("eq_high_db").emit_value(3.0)
    assert live.controller.items[0].tweaks.eq_high_db == 3.0 and live.player is None


def test_undo_restores_the_knobs_and_the_sound(qapp, live):
    live.play_current()
    _settle(qapp, live)
    seen = []
    original = live.player.set_tweaks
    live.player.set_tweaks = lambda t, prepared=None: (seen.append(t), original(t, prepared))[1]
    live.panel.gestureStarted.emit()
    live.panel.knob("presence_db").emit_value(2.0)
    live.panel.knob("presence_db").emit_value(3.0)
    live.panel.gestureEnded.emit()
    assert live.panel.undo_button.isEnabled()
    live.panel.undo_button.click()
    assert live.panel.knob("presence_db").value() == 0.0
    assert live.controller.items[0].tweaks == Tweaks() and seen[-1] == Tweaks()
    live.panel.redo_button.click()
    assert live.controller.items[0].tweaks == Tweaks(presence_db=3.0)


def test_changing_style_stops_playback(qapp, live):
    live.play_current()
    _settle(qapp, live)
    live.style_buttons["Open"].click()
    assert live.player is None


def test_refresh_is_debounced_and_the_latest_wins(qapp, live):
    live.play_current()
    _settle(qapp, live)
    calls, applied = [], []
    real_refresh = live.controller.refresh
    live.controller.refresh = lambda index, tweaks, seconds=60.0, **kw: (calls.append((tweaks, seconds)), real_refresh(index, tweaks, seconds, **kw))[1]
    original = live.player.set_tweaks
    live.player.set_tweaks = lambda t, prepared=None: (applied.append((t, prepared)), original(t, prepared))[1]
    start = time.time()
    for v in (1.0, 2.0, 3.0):
        live.panel.knob("presence_db").emit_value(v)
    assert _pump(qapp, 6.0, lambda: any(p is not None for _, p in applied))
    assert time.time() - start < 3.5
    assert [t.presence_db for t, _ in calls] == [3.0] * len(calls) and len(calls) >= 1
    assert all(t.presence_db == 3.0 for t, p in applied if p is not None)


def test_transport_seek_and_time_label(qapp, live):
    live.play_current()
    _settle(qapp, live)
    live.seek_fraction(0.5)
    live._tick()
    assert abs(live.player.position_s - 3.0) < 0.1
    assert "0:03" in live.time_label.text() and "0:06" in live.time_label.text()


def test_closing_during_playback_is_clean(tmp_path):
    import subprocess, sys, textwrap
    song = tmp_path / "long.wav"
    save_wav(fake_song(20.0), song)
    script = textwrap.dedent(f"""
        import os, time
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        from audora.play.output import FakeOutput
        from audora.ui.controller import AppController
        from audora.ui.main_window import MainWindow
        app = QApplication([])
        w = MainWindow(AppController(), output_factory=lambda sr, ch: (FakeOutput(sr, ch), None))
        w.add_paths([r"{song}"])
        w.worker_thread.wait(60000); app.processEvents()
        w.play_current()
        w.worker_thread.wait(60000); app.processEvents()
        assert w.player is not None and w.player.state == "playing"
        w.panel.knob("presence_db").emit_value(2.0)            # a refresh thread may be running
        w.close()
        print("closed cleanly")
    """)
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=180)
    assert run.returncode == 0, run.stderr[-500:]
    assert "closed cleanly" in run.stdout


class _FailingOutput(FakeOutput):
    def start(self, pull):
        raise OSError("Device unavailable")


def test_a_sound_device_that_will_not_open_shows_a_message_and_leaks_no_thread(qapp, tmp_path):
    """Review finding: the exception escaped the slot, no message was shown, and each Play leaked a render thread."""
    import threading
    w = MainWindow(AppController(), output_factory=lambda sr, ch: (_FailingOutput(sr, ch), None))
    try:
        w.add_paths([_track(tmp_path)])
        _settle(qapp, w)
        before = {t for t in threading.enumerate() if t.name == "audora-render"}
        for _ in range(2):
            w.play_current()
            _settle(qapp, w)
        assert w.player is None
        assert "Device unavailable" in w.audio_message.text()
        assert not {t for t in threading.enumerate() if t.name == "audora-render" and t.is_alive()} - before
        w.start_mastering()
        _settle(qapp, w)
        assert len(w.export("wav", tmp_path / "out")) == 1
    finally:
        w.close()


def test_closing_while_a_job_runs_stops_the_sound_before_waiting_for_it(qapp, live):
    """Review finding: closeEvent waited for the running job first, so the song kept playing (for seconds when a
    big batch was being added) after the window had disappeared."""
    live.play_current()
    _settle(qapp, live)
    assert live.player is not None
    seen = []

    class _Busy:                                              # a job that is still running when the window closes
        def isRunning(self): return True
        def quit(self): seen.append(live.player is None)
        def wait(self, *a): seen.append(live.player is None)

    real = live.worker_thread
    live.worker_thread = _Busy()
    live.close()
    live.worker_thread = real
    assert seen and all(seen)


def test_only_one_recalculation_runs_at_a_time_and_outdated_ones_are_cancelled(qapp, live):
    """Found with the owner's 4-minute song: every knob move started two recalculations of up to 10 s, none
    was ever stopped, they piled up to 40 s each and playback dropped out."""
    import threading
    live.play_current()
    _settle(qapp, live)
    lock, running, peak, finished = threading.Lock(), [0], [0], []

    def slow_refresh(index, tweaks, seconds=60.0, cancel=None):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        try:
            end = time.time() + 1.5
            while time.time() < end:
                if cancel is not None and cancel():
                    raise RuntimeError("cancelled")
                time.sleep(0.01)
            finished.append((tweaks.presence_db, seconds))
            return live.controller.items[index].prepared
        finally:
            with lock:
                running[0] -= 1

    live.controller.refresh = slow_refresh
    for v in (1.0, 2.0, 3.0, 4.0):
        live.panel.knob("presence_db").emit_value(v)
        _pump(qapp, 0.9)
    assert _pump(qapp, 8.0, lambda: (4.0, 60.0) in finished)
    assert peak[0] == 1
    assert {v for v, _ in finished} == {4.0}                  # outdated positions were stopped, not finished


def test_four_songs_are_visible_without_making_the_window_taller(qapp, window):
    """The owner added 3 songs and saw only 2: the list was squeezed to under two rows."""
    from PySide6.QtCore import QSize
    for i in range(4):
        window.track_list.addItem(f"song {i}.wav   -14.4 LUFS   0.0 dBTP")
        window.track_list.item(i).setSizeHint(QSize(0, 31))     # a row as tall as on Windows 11
    window.resize(1000, window.minimumSizeHint().height())      # the smallest the window can be
    window.show()
    qapp.processEvents()
    last = window.track_list.visualItemRect(window.track_list.item(3))
    assert last.bottom() < window.track_list.viewport().height()
    assert window.minimumSizeHint().height() <= 915             # it was 913 before this change


def test_master_is_the_big_button_at_the_bottom_left(qapp, window):
    from PySide6.QtCore import QPoint
    window.resize(1000, window.minimumSizeHint().height())
    window.show()
    qapp.processEvents()
    corner = lambda w: w.mapTo(window, QPoint(0, 0))
    master, export, bar = window.master_button, window.export_wav_button, window.progress_bar
    assert corner(master).y() > corner(window.panel).y() + window.panel.height() - 1      # below the knobs
    assert corner(master).x() < 30                                                        # at the left edge
    assert master.height() >= export.height() + 8 and master.width() >= export.width()    # a bit bigger
    assert abs(corner(bar).y() + bar.height() / 2 - (corner(master).y() + master.height() / 2)) <= 2


def _pick_preset(window, row):
    window.preset_combo.setCurrentIndex(row)
    window.preset_combo.activated.emit(row)


def test_picking_a_genre_preset_sets_style_loudness_and_knobs(qapp, window, tmp_path):
    from audora.presets import GENRE_PRESETS
    window.presets_dir = tmp_path / "presets"                   # no saved presets yet
    window.add_paths([_track(tmp_path)])
    _settle(qapp, window)
    rock = next(p for p in GENRE_PRESETS if p.name == "Rock")
    _pick_preset(window, window.preset_combo.findText("Rock"))
    assert window.style_buttons[rock.style.capitalize()].isChecked()
    assert window.controller.settings.target_lufs == rock.target_lufs
    assert window.controller.items[0].tweaks == rock.tweaks
    assert window.panel.knob("eq_low_db").value() == rock.tweaks.eq_low_db


def test_your_own_preset_may_share_a_genre_name(qapp, window, tmp_path):
    window.presets_dir = tmp_path / "presets"
    window.add_paths([_track(tmp_path)])
    _settle(qapp, window)
    window.controller.set_tweaks(0, Tweaks(presence_db=3.5))
    window.save_preset_as("Pop")
    mine = window.preset_combo.currentIndex()
    assert mine > window.preset_combo.findText("Lo-fi")         # yours is listed after the genres, and selected
    window.controller.set_tweaks(0, Tweaks())
    _pick_preset(window, mine)
    assert window.controller.items[0].tweaks == Tweaks(presence_db=3.5)
