import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from audora.audio import save_wav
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
    assert [p.name for p in written] == ["song_audora.wav"]


def test_preview_toggle_does_not_crash_without_audio(qapp, window, tmp_path):
    good = tmp_path / "song.wav"
    save_wav(fake_song(3.0), good)
    window.add_paths([good])
    _settle(qapp, window)
    window.start_mastering()
    _settle(qapp, window)
    window.track_list.setCurrentRow(0)
    window.preview_button.setChecked(True)
    window.preview_button.setChecked(False)
    assert window.preview_label.text() in {"Original", "Mastered", "Preview unavailable"}


def test_reference_can_be_set_and_cleared(window, tmp_path):
    ref = tmp_path / "my ref.wav"
    save_wav(fake_song(4.0, seed=3), ref)
    assert window.reference_button.isEnabled() and not window.clear_reference_button.isEnabled()
    window.set_reference(ref)
    assert window.controller.reference_name == "my ref.wav"
    assert "my ref.wav" in window.reference_label.text()
    assert window.clear_reference_button.isEnabled()
    window.clear_reference_button.click()
    assert window.controller.reference is None
    assert not window.clear_reference_button.isEnabled()
    assert window.reference_label.text() == "No reference"


def test_bad_reference_shows_a_message_and_keeps_state(window, tmp_path):
    bad = tmp_path / "bad.wav"
    bad.write_text("x")
    window.set_reference(bad)
    assert window.controller.reference is None
    assert "bad.wav" in window.warnings_label.text()


def test_controls_are_locked_while_a_job_runs(qapp, window, tmp_path):
    good = tmp_path / "song.wav"
    save_wav(fake_song(3.0), good)
    window.add_paths([good])
    locked = [window.style_buttons["Warm"], window.target_combo, window.reference_button,
              window.master_button, window.export_wav_button, window.export_mp3_button, window.preview_button]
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
