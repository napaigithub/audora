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
    window.start_mastering()
    window.worker_thread.wait(60000)
    qapp.processEvents()
    window.track_list.setCurrentRow(0)
    window.preview_button.setChecked(True)
    window.preview_button.setChecked(False)
    assert window.preview_label.text() in {"Original", "Mastered", "Preview unavailable"}


def test_reference_button_is_disabled_until_task_12(window):
    assert not window.reference_button.isEnabled()
