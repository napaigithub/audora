"""The AUDORA window: drop tracks, pick a style and loudness, master, compare, export."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Sequence

from PySide6.QtCore import QObject, Qt, QThread, QUrl, Signal
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout,
                               QLabel, QListWidget, QMainWindow, QMessageBox, QProgressBar,
                               QPushButton, QRadioButton, QVBoxLayout, QWidget)

from audora.audio import mp3_supported, save_wav
from audora.styles import TARGETS
from audora.ui.controller import AppController, TrackItem

AUDIO_SUFFIXES = {".wav", ".mp3", ".flac"}
STYLE_LABELS = ("Warm", "Balanced", "Open")
TARGET_CHOICES = (("Streaming (-14 LUFS)", TARGETS["streaming"]),
                  ("Louder (-11 LUFS)", TARGETS["louder"]),
                  ("Loud (-9 LUFS)", TARGETS["loud"]))
STYLESHEET = """
QMainWindow, QWidget { background: #1d1f24; color: #e8e9ec; font-size: 13px; }
QLabel#dropZone { border: 2px dashed #5b6070; border-radius: 10px; padding: 22px; color: #b8bcc8; }
QListWidget { background: #25282f; border: 1px solid #343842; border-radius: 6px; }
QPushButton { background: #3a63d8; color: white; border: 0; border-radius: 6px; padding: 7px 14px; }
QPushButton:disabled { background: #343842; color: #7b8090; }
QPushButton:checked { background: #2a9d6f; }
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


class MasterWorker(QObject):
    progress = Signal(int, int)
    finished = Signal()

    def __init__(self, controller: AppController) -> None:
        super().__init__()
        self._controller = controller

    def run(self) -> None:
        try:
            self._controller.master_all(lambda done, total: self.progress.emit(done, total))
        finally:
            self.finished.emit()


class MainWindow(QMainWindow):
    def __init__(self, controller: AppController) -> None:
        super().__init__()
        self.controller = controller
        self.worker_thread: QThread | None = None
        self._worker: MasterWorker | None = None
        self._player = None
        self._audio_out = None
        self._preview_files: dict[str, Path] = {}
        self.setWindowTitle("AUDORA")
        self.resize(760, 640)
        self.setStyleSheet(STYLESHEET)
        self._build()

    # -- layout ----------------------------------------------------------------------------
    def _build(self) -> None:
        root = QWidget()
        layout = QVBoxLayout(root)

        self.drop_zone = DropZone()
        self.drop_zone.files_dropped.connect(self.add_paths)
        add_button = QPushButton("Add files…")
        add_button.clicked.connect(self._browse)
        layout.addWidget(self.drop_zone)
        layout.addWidget(add_button, alignment=Qt.AlignLeft)

        self.track_list = QListWidget()
        self.track_list.currentRowChanged.connect(lambda _row: self._show_selection())
        layout.addWidget(self.track_list, stretch=1)

        style_row = QHBoxLayout()
        style_row.addWidget(QLabel("Style:"))
        self.style_buttons: dict[str, QRadioButton] = {}
        group = QButtonGroup(self)
        for label in STYLE_LABELS:
            button = QRadioButton(label)
            button.setChecked(label == "Balanced")
            button.clicked.connect(lambda _checked=False, name=label.lower(): self._set_style(name))
            group.addButton(button)
            style_row.addWidget(button)
            self.style_buttons[label] = button
        style_row.addStretch()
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
        self.reference_button = QPushButton("Reference…")
        self.reference_button.setToolTip("Match tone and loudness to a track you like")
        self.reference_button.clicked.connect(self._browse_reference)
        self.reference_label = QLabel("No reference")
        self.clear_reference_button = QPushButton("Clear")
        self.clear_reference_button.setEnabled(False)
        self.clear_reference_button.clicked.connect(lambda: self.set_reference(None))
        target_row.addWidget(self.target_combo)
        target_row.addWidget(self.custom_target)
        target_row.addStretch()
        target_row.addWidget(self.reference_button)
        target_row.addWidget(self.reference_label)
        target_row.addWidget(self.clear_reference_button)
        layout.addLayout(target_row)

        action_row = QHBoxLayout()
        self.master_button = QPushButton("Master")
        self.master_button.clicked.connect(self.start_mastering)
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        action_row.addWidget(self.master_button)
        action_row.addWidget(self.progress_bar, stretch=1)
        layout.addLayout(action_row)

        preview_row = QHBoxLayout()
        self.preview_button = QPushButton("Preview A/B")
        self.preview_button.setCheckable(True)
        self.preview_button.toggled.connect(self._toggle_preview)
        self.ab_button = QPushButton("Switch A/B")
        self.ab_button.clicked.connect(self._switch_ab)
        self.preview_label = QLabel("Original")
        preview_row.addWidget(self.preview_button)
        preview_row.addWidget(self.ab_button)
        preview_row.addWidget(self.preview_label)
        preview_row.addStretch()
        layout.addLayout(preview_row)

        self.readout = QLabel("")
        self.warnings_label = QLabel("")
        self.warnings_label.setWordWrap(True)
        layout.addWidget(self.readout)
        layout.addWidget(self.warnings_label)

        export_row = QHBoxLayout()
        self.export_wav_button = QPushButton("Export WAV")
        self.export_wav_button.clicked.connect(lambda: self.export("wav"))
        self.export_mp3_button = QPushButton("Export MP3")
        self.export_mp3_button.clicked.connect(lambda: self.export("mp3"))
        if not (mp3_supported() or shutil.which("ffmpeg")):
            self.export_mp3_button.setEnabled(False)
            self.export_mp3_button.setToolTip("No MP3 encoder found")
        export_row.addStretch()
        export_row.addWidget(self.export_wav_button)
        export_row.addWidget(self.export_mp3_button)
        layout.addLayout(export_row)

        self.setCentralWidget(root)
        self.statusBar().showMessage("Drop one or more Suno tracks to begin")

    # -- loading and settings ----------------------------------------------------------------
    def _browse(self) -> None:
        names, _ = QFileDialog.getOpenFileNames(self, "Add tracks", "", "Audio (*.wav *.mp3 *.flac)")
        if names:
            self.add_paths([Path(n) for n in names])

    def add_paths(self, paths: Sequence[Path]) -> None:
        first_new = len(self.controller.items)
        self.controller.add_files(expand_paths(paths))
        self._refresh_list()
        if len(self.controller.items) > first_new:
            self.track_list.setCurrentRow(first_new)

    def _browse_reference(self) -> None:
        name, _ = QFileDialog.getOpenFileName(self, "Choose a reference track", "", "Audio (*.wav *.mp3 *.flac)")
        if name:
            self.set_reference(Path(name))

    def set_reference(self, path: Path | None) -> None:
        try:
            self.controller.set_reference(path)
        except ValueError as exc:
            self.warnings_label.setText(f"Reference failed: {exc}")
            return
        name = self.controller.reference_name
        self.reference_label.setText(f"Reference: {name} (loudness follows it)" if name else "No reference")
        self.clear_reference_button.setEnabled(name is not None)
        self._refresh_list()

    def _set_style(self, name: str) -> None:
        self.controller.set_style(name)
        self._refresh_list()

    def _target_changed(self) -> None:
        index = self.target_combo.currentIndex()
        custom = index >= len(TARGET_CHOICES)
        self.custom_target.setEnabled(custom)
        self.controller.set_target(self.custom_target.value() if custom else TARGET_CHOICES[index][1])
        self._refresh_list()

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
        if self.worker_thread is not None and self.worker_thread.isRunning():
            return
        self._stop_preview()
        self.master_button.setEnabled(False)
        self.progress_bar.setValue(0)
        self.statusBar().showMessage("Mastering…")
        self.worker_thread = QThread(self)
        self._worker = MasterWorker(self.controller)
        self._worker.moveToThread(self.worker_thread)
        self.worker_thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_mastered)
        # quit() is thread-safe; connect directly so the thread ends even if the UI thread is busy
        self._worker.finished.connect(self.worker_thread.quit, Qt.DirectConnection)
        self.worker_thread.start()

    def _on_progress(self, done: int, total: int) -> None:
        self.progress_bar.setMaximum(max(total, 1))
        self.progress_bar.setValue(done)

    def _on_mastered(self) -> None:
        self.master_button.setEnabled(True)
        self.progress_bar.setMaximum(1)
        self.progress_bar.setValue(1)
        self.statusBar().showMessage("Done. Preview with A/B, then export.")
        self._refresh_list()

    # -- A/B preview -----------------------------------------------------------------------
    def _ensure_player(self) -> bool:
        if self._player is not None:
            return True
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
            self._player = QMediaPlayer(self)
            self._audio_out = QAudioOutput(self)
            self._player.setAudioOutput(self._audio_out)
            return True
        except Exception:
            self._player = None
            return False

    def _toggle_preview(self, on: bool) -> None:
        if not on:
            self._stop_preview()
            return
        row = self.track_list.currentRow()
        item = self._selected()
        if item is None or item.mastered_path is None or not self._ensure_player():
            self.preview_label.setText("Preview unavailable")
            self.preview_button.blockSignals(True)
            self.preview_button.setChecked(False)
            self.preview_button.blockSignals(False)
            return
        try:
            original, mastered = self.controller.preview_pair(row)
            for name, audio in (("Original", original), ("Mastered", mastered)):
                path = self.controller.spill_dir / f"preview-{name.lower()}.wav"
                save_wav(audio, path, subtype="PCM_16")
                self._preview_files[name] = path
        except Exception as exc:
            self.warnings_label.setText(f"Preview failed: {exc}")
            self.preview_label.setText("Preview unavailable")
            return
        self._play("Mastered", 0)

    def _play(self, which: str, position_ms: int) -> None:
        self._player.setSource(QUrl.fromLocalFile(str(self._preview_files[which])))
        self._player.setPosition(position_ms)
        self._player.play()
        self.preview_label.setText(which)

    def _switch_ab(self) -> None:
        if self._player is None or not self.preview_button.isChecked():
            return
        position = self._player.position()
        self._play("Original" if self.preview_label.text() == "Mastered" else "Mastered", position)

    def _stop_preview(self) -> None:
        if self._player is not None:
            self._player.stop()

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
        self.statusBar().showMessage(f"Saved {len(written)} file(s) to {out_dir}")
        return written

    def closeEvent(self, event) -> None:
        self._stop_preview()
        self.controller.close()
        super().closeEvent(event)
