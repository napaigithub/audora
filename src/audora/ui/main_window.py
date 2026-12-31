"""The AUDORA window: drop tracks, play them through the live mastering chain, turn the knobs, export."""
from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import Callable, Sequence

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QInputDialog,
                               QLabel, QListWidget, QMainWindow, QMessageBox, QProgressBar,
                               QPushButton, QSlider, QVBoxLayout, QWidget)

from audora.audio import load_audio, mp3_supported
from audora.play.output import AudioOutput, open_output
from audora.play.player import LivePlayer
from audora.presets import GENRE_PRESETS, Preset, default_folder, list_presets, load_preset, save_preset
from audora.stream.tweaks import Tweaks
from audora.styles import TARGETS
from audora.ui.controller import AppController, TrackItem
from audora.ui.panel import ControlPanel

QUICK_REFRESH_MS = 150          # after the last knob move: estimate the loudness change from 10 s
SETTLE_REFRESH_MS = 700         # and then from the full 60 s, which is more accurate
LIST_MIN_HEIGHT = 130           # four songs without scrolling
TICK_MS = 50                    # meters, spectrum and position update at 20 Hz

AUDIO_SUFFIXES = {".wav", ".mp3", ".flac"}
STYLE_LABELS = ("Warm", "Balanced", "Open")
TARGET_CHOICES = (("Streaming (-14 LUFS)", TARGETS["streaming"]),
                  ("Louder (-11 LUFS)", TARGETS["louder"]),
                  ("Loud (-9 LUFS)", TARGETS["loud"]))
STYLESHEET = """
QMainWindow, QWidget { background: #1d1f24; color: #e8e9ec; font-size: 13px; }
QLabel#dropZone { border: 2px dashed #5b6070; border-radius: 10px; padding: 8px; color: #b8bcc8; }
QListWidget { background: #25282f; border: 1px solid #343842; border-radius: 6px; }
QPushButton { background: #3a63d8; color: white; border: 0; border-radius: 6px; padding: 7px 14px; }
QPushButton:disabled { background: #343842; color: #7b8090; }
QPushButton:checked { background: #2a9d6f; }
QPushButton#styleButton { background: #343842; color: #c3c6cf; }
QPushButton#styleButton:checked { background: #2a9d6f; color: white; font-weight: bold; }
QPushButton#masterButton { font-size: 16px; font-weight: bold; padding: 11px 36px; }
QProgressBar { border: 1px solid #343842; border-radius: 4px; text-align: center; }
"""


def expand_paths(paths: Sequence[Path]) -> list[Path]:
    """Folders become the audio files inside them; everything else passes through."""
    found: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            found.extend(sorted(f for f in p.iterdir() if f.suffix.lower() in AUDIO_SUFFIXES))
        else:
            found.append(p)
    return found


class DropZone(QLabel):
    files_dropped = Signal(list)

    def __init__(self) -> None:
        super().__init__("Drop your Suno tracks here")
        self.setObjectName("dropZone")
        self.setAlignment(Qt.AlignCenter)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.files_dropped.emit(paths)


class _Job(QObject):
    """Runs one function on a background thread, reporting progress."""
    progress = Signal(int, int)
    finished = Signal()

    def __init__(self, fn) -> None:
        super().__init__()
        self._fn = fn

    def run(self) -> None:
        try:
            self._fn(lambda done, total: self.progress.emit(done, total))
        finally:
            self.finished.emit()


class MainWindow(QMainWindow):
    refreshed = Signal(int, int, object)          # generation, track index, PreparedTrack

    def __init__(self, controller: AppController,
                 output_factory: Callable[[int, int], tuple[AudioOutput | None, str | None]] = open_output) -> None:
        super().__init__()
        self.controller = controller
        self.output_factory = output_factory
        self.worker_thread: QThread | None = None
        self._worker: _Job | None = None
        self._busy = False
        self._on_done = None
        self.player: LivePlayer | None = None
        self._player_index: int | None = None
        self._staged: tuple | None = None
        self._prepare_error: str | None = None
        self._no_audio = False
        self._refresh_gen = 0
        self._refresh_lock = threading.Lock()      # one recalculation at a time
        self._refreshed_for = (-1, 0.0)            # (generation, seconds) of the best result so far
        self._tick_timer = QTimer(self)
        self._tick_timer.timeout.connect(self._tick)
        self._quick_timer, self._settle_timer = QTimer(self), QTimer(self)
        for timer, seconds in ((self._quick_timer, 10.0), (self._settle_timer, 60.0)):
            timer.setSingleShot(True)
            timer.timeout.connect(lambda seconds=seconds: self._run_refresh(seconds))
        self.refreshed.connect(self._on_refreshed)
        self.setWindowTitle("AUDORA")
        self.resize(1000, 900)
        self.setStyleSheet(STYLESHEET)
        self._build()
        self.presets_dir = default_folder()

    # -- layout ----------------------------------------------------------------------------
    def _build(self) -> None:
        root = QWidget()
        layout = QVBoxLayout(root)

        self.drop_zone = DropZone()
        self.drop_zone.files_dropped.connect(self.add_paths)
        self.add_button = QPushButton("Add files…")
        self.add_button.clicked.connect(self._browse)
        add_row = QHBoxLayout()                          # side by side: leaves height for the song list
        add_row.addWidget(self.drop_zone, stretch=1)
        add_row.addWidget(self.add_button)
        layout.addLayout(add_row)

        self.track_list = QListWidget()
        self.track_list.setMinimumHeight(LIST_MIN_HEIGHT)
        self.track_list.currentRowChanged.connect(self._on_row_changed)
        layout.addWidget(self.track_list, stretch=1)

        style_row = QHBoxLayout()
        style_row.addWidget(QLabel("Style:"))
        self.style_buttons: dict[str, QPushButton] = {}
        group = QButtonGroup(self)                      # exclusive: exactly one style stays highlighted
        for label in STYLE_LABELS:
            button = QPushButton(label)
            button.setObjectName("styleButton")
            button.setCheckable(True)
            button.setChecked(label == "Balanced")
            button.clicked.connect(lambda _checked=False, name=label.lower(): self._set_style(name))
            group.addButton(button)
            style_row.addWidget(button)
            self.style_buttons[label] = button
        style_row.addStretch()
        self.preset_combo = QComboBox()
        self.preset_combo.setMinimumWidth(160)
        self.preset_combo.setToolTip("Apply a genre or saved preset to the selected track")
        self.preset_combo.activated.connect(self._apply_preset)
        self.save_preset_button = QPushButton("Save preset…")
        self.save_preset_button.clicked.connect(self._ask_preset_name)
        style_row.addWidget(self.preset_combo)
        style_row.addWidget(self.save_preset_button)
        layout.addLayout(style_row)

        target_row = QHBoxLayout()
        target_row.addWidget(QLabel("Loudness:"))
        self.target_combo = QComboBox()
        for text, _ in TARGET_CHOICES:
            self.target_combo.addItem(text)
        self.target_combo.addItem("Custom…")
        self.custom_target = QDoubleSpinBox()
        self.custom_target.setRange(-30.0, -5.0)
        self.custom_target.setSingleStep(0.5)
        self.custom_target.setSuffix(" LUFS")
        self.custom_target.setValue(-14.0)
        self.custom_target.setEnabled(False)
        self.target_combo.currentIndexChanged.connect(self._target_changed)
        self.custom_target.valueChanged.connect(lambda _v: self._target_changed())
        target_row.addWidget(self.target_combo)
        target_row.addWidget(self.custom_target)
        target_row.addStretch()
        layout.addLayout(target_row)


        transport = QHBoxLayout()
        self.play_button = QPushButton("▶ Play")
        self.play_button.setEnabled(False)
        self.play_button.clicked.connect(self.play_current)
        self.position_slider = QSlider(Qt.Horizontal)
        self.position_slider.setRange(0, 1000)
        self.position_slider.sliderReleased.connect(lambda: self.seek_fraction(self.position_slider.value() / 1000))
        self.time_label = QLabel("0:00 / 0:00")
        transport.addWidget(self.play_button)
        transport.addWidget(self.position_slider, stretch=1)
        transport.addWidget(self.time_label)
        layout.addLayout(transport)
        self.audio_message = QLabel("")
        self.audio_message.setWordWrap(True)
        layout.addWidget(self.audio_message)

        self.panel = ControlPanel()
        self.panel.set_enabled_for_playback(False)
        self.panel.tweaksChanged.connect(self._on_tweaks_changed)
        self.panel.gestureStarted.connect(lambda: self._with_index(self.controller.begin_gesture))
        self.panel.gestureEnded.connect(lambda: self._with_index(self.controller.end_gesture))
        self.panel.undoRequested.connect(lambda: self._history_step(self.controller.undo))
        self.panel.redoRequested.connect(lambda: self._history_step(self.controller.redo))
        self.panel.resetRequested.connect(lambda: self._history_step(self.controller.reset_tweaks))
        self.panel.bypassToggled.connect(lambda on: self.player and self.player.set_bypass(on))
        self.panel.gainMatchToggled.connect(lambda on: self.player and self.player.set_gain_match(on))
        layout.addWidget(self.panel, stretch=2)

        self.readout = QLabel("")
        self.warnings_label = QLabel("")
        self.warnings_label.setWordWrap(True)
        layout.addWidget(self.readout)
        layout.addWidget(self.warnings_label)

        self.master_button = QPushButton("Master")        # bottom left: the last step before exporting
        self.master_button.setObjectName("masterButton")
        self.master_button.clicked.connect(self.start_mastering)
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        export_row = QHBoxLayout()
        export_row.addWidget(self.master_button)
        export_row.addWidget(self.progress_bar, stretch=1)
        self.export_wav_button = QPushButton("Export WAV")
        self.export_wav_button.clicked.connect(lambda: self.export("wav"))
        self.export_mp3_button = QPushButton("Export MP3")
        self.export_mp3_button.clicked.connect(lambda: self.export("mp3"))
        if not (mp3_supported() or shutil.which("ffmpeg")):
            self.export_mp3_button.setEnabled(False)
            self.export_mp3_button.setToolTip("No MP3 encoder found")
        export_row.addWidget(self.export_wav_button)
        export_row.addWidget(self.export_mp3_button)
        layout.addLayout(export_row)

        self.setCentralWidget(root)
        self.statusBar().showMessage("Drop one or more Suno tracks to begin")
        self._lockable = [self.add_button, *self.style_buttons.values(), self.target_combo, self.custom_target,
                          self.preset_combo, self.save_preset_button, self.master_button,
                          self.play_button, self.position_slider, self.export_wav_button, self.export_mp3_button]

    # -- background jobs: the window stays responsive and nothing can be changed mid-run ----------
    def _set_locked(self, locked: bool) -> None:
        self.drop_zone.setAcceptDrops(not locked)
        for widget in self._lockable:
            widget.setEnabled(not locked)
        self.panel.setEnabled(not locked)
        if not locked:
            self._update_transport()
            self.custom_target.setEnabled(self.target_combo.currentIndex() >= len(TARGET_CHOICES))
            self.export_mp3_button.setEnabled(bool(mp3_supported() or shutil.which("ffmpeg")))

    def _start_job(self, fn, on_done) -> bool:
        if self._busy:
            self.statusBar().showMessage("Please wait for the current job to finish")
            return False
        self._busy = True
        self._on_done = on_done
        self._set_locked(True)
        self.progress_bar.setMaximum(1)
        self.progress_bar.setValue(0)
        thread = QThread(self)
        job = _Job(fn)
        job.moveToThread(thread)
        thread.started.connect(job.run)
        job.progress.connect(self._on_progress)
        # quit() is thread-safe; connect directly so the thread ends even if the UI thread is busy
        job.finished.connect(thread.quit, Qt.DirectConnection)
        job.finished.connect(self._job_finished)          # bound method: runs on the UI thread
        self.worker_thread, self._worker = thread, job
        thread.start()
        return True

    def _job_finished(self) -> None:
        self._busy = False
        self._set_locked(False)
        self.progress_bar.setMaximum(1)
        self.progress_bar.setValue(1)
        done, self._on_done = self._on_done, None
        if done is not None:
            done()

    # -- loading and settings ----------------------------------------------------------------
    def _browse(self) -> None:
        names, _ = QFileDialog.getOpenFileNames(self, "Add tracks", "", "Audio (*.wav *.mp3 *.flac)")
        if names:
            self.add_paths([Path(n) for n in names])

    def add_paths(self, paths: Sequence[Path]) -> None:
        found = expand_paths(paths)
        first_new = len(self.controller.items)

        def finished() -> None:
            self._refresh_list()
            if len(self.controller.items) > first_new:
                self.track_list.setCurrentRow(first_new)
            self.statusBar().showMessage(f"Added {len(found)} file(s). Press Master when ready.")

        self.statusBar().showMessage("Analyzing…")
        self._start_job(lambda progress: self.controller.add_files(found, progress), finished)

    def _set_style(self, name: str) -> None:
        self.stop_playback()
        self.controller.set_style(name)
        self._refresh_list()

    def _target_changed(self) -> None:
        index = self.target_combo.currentIndex()
        custom = index >= len(TARGET_CHOICES)
        self.custom_target.setEnabled(custom)
        self.stop_playback()
        self.controller.set_target(self.custom_target.value() if custom else TARGET_CHOICES[index][1])
        self.panel.set_default_loudness(self.controller.settings.target_lufs)
        self._refresh_list()

    # -- presets -----------------------------------------------------------------------------
    @property
    def presets_dir(self) -> Path:
        return self._presets_dir

    @presets_dir.setter
    def presets_dir(self, folder: Path) -> None:
        self._presets_dir = Path(folder)
        self._reload_presets()

    def _reload_presets(self, select: str | None = None) -> None:
        self.preset_combo.clear()
        self.preset_combo.addItem("Presets…", None)
        for preset in GENRE_PRESETS:
            self.preset_combo.addItem(preset.name, preset)
        saved = list_presets(self._presets_dir)
        if saved:
            self.preset_combo.insertSeparator(self.preset_combo.count())    # yours, below the genres
        chosen = 0
        for name, path in saved:
            self.preset_combo.addItem(name, path)
            if name == select:
                chosen = self.preset_combo.count() - 1
        self.preset_combo.setCurrentIndex(chosen)

    def _ask_preset_name(self) -> None:
        name, ok = QInputDialog.getText(self, "Save preset", "Name for this preset:")
        if ok:
            self.save_preset_as(name)

    def save_preset_as(self, name: str) -> None:
        """Save the style, loudness and the selected track's knobs under `name`."""
        index = self._current_index()
        tweaks = self.controller.items[index].tweaks if index is not None else Tweaks()
        try:
            save_preset(name, self.controller.settings.style, self.controller.settings.target_lufs,
                        tweaks, self._presets_dir)
        except (ValueError, OSError) as exc:
            self.warnings_label.setText(f"Preset not saved: {exc}")
            return
        self._reload_presets(select=name.strip())
        self.statusBar().showMessage(f"Saved preset \"{name.strip()}\".")

    def _apply_preset(self, combo_index: int) -> None:
        chosen = self.preset_combo.itemData(combo_index)
        if chosen is None:
            return
        try:
            preset = chosen if isinstance(chosen, Preset) else load_preset(chosen)
        except ValueError as exc:
            self.warnings_label.setText(str(exc))
            return
        self.stop_playback()
        self.style_buttons[preset.style.capitalize()].setChecked(True)
        self.controller.set_style(preset.style)
        self._show_target(preset.target_lufs)
        index = self._current_index()
        if index is not None:
            self.controller.set_tweaks(index, preset.tweaks)
            self.panel.set_tweaks(self.controller.items[index].tweaks)
            self._after_tweak_change(index)
        else:
            self.panel.set_tweaks(preset.tweaks)
        self._refresh_list()
        self.statusBar().showMessage(f"Applied preset \"{preset.name}\". Press Master or Play.")

    def _show_target(self, lufs: float) -> None:
        """Point the loudness controls at `lufs` (a named choice, or Custom) and apply it."""
        named = next((i for i, (_, value) in enumerate(TARGET_CHOICES) if value == lufs), None)
        for widget in (self.target_combo, self.custom_target):
            widget.blockSignals(True)
        self.custom_target.setValue(lufs)
        self.target_combo.setCurrentIndex(len(TARGET_CHOICES) if named is None else named)
        for widget in (self.target_combo, self.custom_target):
            widget.blockSignals(False)
        self._target_changed()

    # -- list and readout ------------------------------------------------------------------
    @staticmethod
    def _row_text(item: TrackItem) -> str:
        if item.error and item.analysis is None:
            return f"{item.path.name}   ⚠ {item.error}"
        before = item.analysis
        if item.after is not None:
            return (f"{item.path.name}   {before.loudness_lufs:.1f} → {item.after.loudness_lufs:.1f} LUFS"
                    f"   {item.after.true_peak_dbtp:.1f} dBTP")
        return f"{item.path.name}   {before.loudness_lufs:.1f} LUFS   {before.true_peak_dbtp:.1f} dBTP"

    def _refresh_list(self) -> None:
        row = self.track_list.currentRow()
        self.track_list.blockSignals(True)
        self.track_list.clear()
        for item in self.controller.items:
            self.track_list.addItem(self._row_text(item))
        if 0 <= row < self.track_list.count():
            self.track_list.setCurrentRow(row)
        self.track_list.blockSignals(False)
        self._show_selection()

    def _selected(self) -> TrackItem | None:
        row = self.track_list.currentRow()
        return self.controller.items[row] if 0 <= row < len(self.controller.items) else None

    def _show_selection(self) -> None:
        item = self._selected()
        if item is None or item.analysis is None:
            self.readout.setText("")
            self.warnings_label.setText(item.error if item and item.error else "")
            return
        if item.after is not None:
            self.readout.setText(f"Before: {item.analysis.loudness_lufs:.1f} LUFS   "
                                 f"After: {item.after.loudness_lufs:.1f} LUFS "
                                 f"({item.after.true_peak_dbtp:.1f} dBTP)")
        else:
            self.readout.setText(f"Before: {item.analysis.loudness_lufs:.1f} LUFS   (not mastered yet)")
        self.warnings_label.setText("\n".join(item.warnings) or (item.error or ""))

    # -- mastering (on a worker thread so the window stays responsive) -----------------------
    def start_mastering(self) -> None:
        if self._busy:
            return
        self.stop_playback()
        self.statusBar().showMessage("Mastering…")
        self._start_job(lambda progress: self.controller.master_all(progress), self._on_mastered)

    def _on_progress(self, done: int, total: int) -> None:
        self.progress_bar.setMaximum(max(total, 1))
        self.progress_bar.setValue(done)

    def _on_mastered(self) -> None:
        self.statusBar().showMessage("Done. Press Play to listen, or export.")
        self._refresh_list()

    # -- live playback -------------------------------------------------------------------------
    def _current_index(self) -> int | None:
        row = self.track_list.currentRow()
        return row if 0 <= row < len(self.controller.items) else None

    def _with_index(self, fn) -> None:
        index = self._current_index()
        if index is not None:
            fn(index)

    def _on_row_changed(self, row: int) -> None:
        if self.player is not None and row != self._player_index:
            self.stop_playback()
        self._no_audio = False
        index = self._current_index()
        if index is not None:
            item = self.controller.items[index]
            self.panel.set_default_loudness(self.controller.settings.target_lufs)
            self.panel.set_tweaks(item.tweaks)
            self.panel.set_history_state(item.history.can_undo, item.history.can_redo)
        self._show_selection()
        self._update_transport()

    def _update_transport(self) -> None:
        index = self._current_index()
        usable = index is not None and self.controller.items[index].analysis is not None
        self.play_button.setEnabled(bool(usable) and not self._busy and not self._no_audio)
        playing = self.player is not None and self.player.state == "playing"
        self.play_button.setText("⏸ Pause" if playing else "▶ Play")

    def play_current(self) -> None:
        index = self._current_index()
        if index is None or self.controller.items[index].analysis is None:
            self.statusBar().showMessage("Select a track that loaded correctly first.")
            return
        if self.player is not None and self._player_index == index:
            if self.player.state == "playing":
                self.player.pause()
            else:
                self.player.play()
            self._update_transport()
            return
        self.stop_playback()
        self._staged, self._prepare_error = None, None
        item = self.controller.items[index]

        def work(progress) -> None:
            try:
                self._staged = (index, self.controller.prepare(index, progress), load_audio(item.path))
            except Exception as exc:
                self._prepare_error = str(exc) or type(exc).__name__

        self.statusBar().showMessage("Preparing the track…")
        self._start_job(work, self._on_prepared)

    def _on_prepared(self) -> None:
        staged, self._staged = self._staged, None
        if staged is None:
            self.audio_message.setText(f"Could not prepare the track: {self._prepare_error}")
            return
        index, prepared, audio = staged
        if index != self._current_index():
            return                                   # the selection moved on while preparing
        output, message = self.output_factory(prepared.plan.sr, prepared.plan.channels)
        if output is None:
            self._no_audio = True
            self.audio_message.setText(f"Live playback unavailable: {message}. You can still master and export.")
            self._update_transport()
            return
        item = self.controller.items[index]
        self.audio_message.setText("")
        try:
            self.player = LivePlayer(audio, prepared, output)
        except Exception as exc:                     # a device that exists but will not open
            self.player = None
            self._no_audio = True
            self.audio_message.setText(f"Live playback unavailable: The audio output could not be opened: {exc}. "
                                       "You can still master and export.")
            self.statusBar().showMessage("")
            self._update_transport()
            return
        self._player_index = index
        self.panel.set_default_loudness(self.controller.settings.target_lufs)
        self.panel.set_tweaks(item.tweaks)
        self.panel.set_enabled_for_playback(True)
        self.player.play()
        self._tick_timer.start(TICK_MS)
        self._update_transport()
        self.statusBar().showMessage("Playing. Move any knob while it plays.")

    def stop_playback(self) -> None:
        self._tick_timer.stop()
        self._quick_timer.stop()
        self._settle_timer.stop()
        self._refresh_gen += 1                       # any refresh still running is now stale
        player, self.player, self._player_index = self.player, None, None
        if player is not None:
            player.close()
        self.panel.set_enabled_for_playback(False)
        self.panel.bypass_button.setChecked(False)
        self.panel.gain_match_button.setChecked(False)
        self.position_slider.setValue(0)
        self.time_label.setText("0:00 / 0:00")
        self._update_transport()

    def seek_fraction(self, fraction: float) -> None:
        if self.player is not None:
            self.player.seek(min(max(fraction, 0.0), 1.0) * self.player.duration_s)

    @staticmethod
    def _clock(seconds: float) -> str:
        return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"

    def _tick(self) -> None:
        player = self.player
        if player is None:
            return
        if not self.position_slider.isSliderDown():
            self.position_slider.setValue(int(round(player.position_s / player.duration_s * 1000)))
        self.time_label.setText(f"{self._clock(player.position_s)} / {self._clock(player.duration_s)}")
        self.panel.set_meters(player.meters())
        if player.state == "ended":
            self._update_transport()

    # -- knobs ---------------------------------------------------------------------------------
    def _on_tweaks_changed(self, tweaks) -> None:
        index = self._current_index()
        if index is None:
            return
        self.controller.set_tweaks(index, tweaks)
        self._after_tweak_change(index)

    def _history_step(self, step) -> None:
        index = self._current_index()
        if index is None:
            return
        self.panel.set_tweaks(step(index))
        self._after_tweak_change(index)

    def _after_tweak_change(self, index: int) -> None:
        item = self.controller.items[index]
        self.panel.set_history_state(item.history.can_undo, item.history.can_redo)
        self._refresh_list()
        if self.player is not None and self._player_index == index:
            self.player.set_tweaks(item.tweaks)                 # the knobs now
            self._refresh_gen += 1
            self._quick_timer.start(QUICK_REFRESH_MS)           # the loudness gain a moment later
            self._settle_timer.start(SETTLE_REFRESH_MS)

    def _run_refresh(self, seconds: float) -> None:
        index = self._player_index
        if index is None:
            return
        generation, tweaks = self._refresh_gen, self.controller.items[index].tweaks

        def outdated() -> bool:
            return generation != self._refresh_gen             # a newer knob move, or playback stopped

        def work() -> None:
            # one at a time, and an outdated one stops early: piled-up recalculations starve the sound card
            with self._refresh_lock:
                done_generation, done_seconds = self._refreshed_for
                if outdated() or (done_generation == generation and done_seconds >= seconds):
                    return
                try:
                    prepared = self.controller.refresh(index, tweaks, seconds, cancel=outdated)
                except Exception:
                    return
                self._refreshed_for = (generation, seconds)
                self.refreshed.emit(generation, index, prepared)

        threading.Thread(target=work, name="audora-refresh", daemon=True).start()

    def _on_refreshed(self, generation: int, index: int, prepared) -> None:
        if generation != self._refresh_gen or self.player is None or index != self._player_index:
            return                                               # a newer knob move has superseded this
        self.player.set_tweaks(self.controller.items[index].tweaks, prepared)

    # -- export ----------------------------------------------------------------------------
    def export(self, fmt: str, out_dir: Path | None = None) -> list[Path]:
        """Export every mastered track. Without out_dir the user is asked where to save."""
        mastered = [i for i in self.controller.items if i.mastered_path is not None]
        if not mastered:
            self.statusBar().showMessage("Nothing to export yet. Master your tracks first.")
            return []
        if out_dir is None:
            chosen = QFileDialog.getExistingDirectory(self, "Choose where to save", str(mastered[0].path.parent))
            if not chosen:
                return []
            out_dir = Path(chosen)
        try:
            written = self.controller.export(None, out_dir, fmt)
        except Exception as exc:
            QMessageBox.warning(self, "Export failed", str(exc))
            return []
        message = f"Saved {len(written)} file(s) to {out_dir}"
        if self.controller.export_failures:
            self.warnings_label.setText("Not exported:\n" + "\n".join(self.controller.export_failures))
            message += f" ({len(self.controller.export_failures)} failed)"
        self.statusBar().showMessage(message)
        return written

    def closeEvent(self, event) -> None:
        self.hide()
        self.stop_playback()                          # first: a long job must not keep the sound playing
        self.controller.cancel()                      # stop after the track being mastered
        if self.worker_thread is not None and self.worker_thread.isRunning():
            self.worker_thread.quit()
            self.worker_thread.wait()                 # never delete the working folder under a running job
        self.controller.close()
        super().closeEvent(event)
