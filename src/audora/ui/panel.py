"""The control panel: every manual knob, the transport helpers (Gain Match, Bypass, Undo...) and the meters."""
from __future__ import annotations

import dataclasses
import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QGridLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton, QSlider,
                               QVBoxLayout, QWidget)

from audora.play.player import MeterReading
from audora.stream.tweaks import KNOB_RANGES, Tweaks
from audora.ui.knob import Knob
from audora.ui.spectrum import SpectrumView

# field -> (title, decimals, unit, default)
_KNOBS = {
    "eq_low_db": ("Low", 1, "dB", 0.0), "eq_mid_db": ("Mid", 1, "dB", 0.0), "eq_high_db": ("High", 1, "dB", 0.0),
    "presence_db": ("Amount", 1, "dB", 0.0),
    "deess_amount_db": ("Amount", 1, "dB", 0.0), "deess_freq_hz": ("Frequency", 0, "Hz", 7000.0),
    "compression_pct": ("Compression", 0, "%", 0.0), "character": ("Character", 2, "", 0.0),
    "saturation": ("Saturation", 2, "", 0.0),
    "loudness_lufs": ("Amount", 1, "LUFS", -14.0),
}


# how far one scroll notch moves each knob: (normal, with Shift)
_SCROLL_STEPS = {
    "eq_low_db": (0.5, 0.1), "eq_mid_db": (0.5, 0.1), "eq_high_db": (0.5, 0.1), "presence_db": (0.5, 0.1),
    "deess_amount_db": (0.5, 0.1), "deess_freq_hz": (250, 50), "compression_pct": (5, 1),
    "character": (0.05, 0.01), "saturation": (0.05, 0.01), "loudness_lufs": (0.5, 0.1),
}


class MeterBar(QWidget):
    """A horizontal level bar with a number: "-9.2 LUFS" or "-1.0 dBTP"."""

    def __init__(self, unit: str, minimum_db: float, maximum_db: float) -> None:
        super().__init__()
        self.unit, self._min, self._max = unit, minimum_db, maximum_db
        self._value = float("-inf")
        self.setMinimumHeight(18)
        self.label = QLabel("--")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addStretch()
        layout.addWidget(self.label)
        self.text = "--"

    def set_value(self, value_db: float) -> None:
        self._value = value_db
        self.text = "--" if not math.isfinite(value_db) else f"{value_db:.1f} {self.unit}"
        self.label.setText(self.text)
        self.update()

    def paintEvent(self, event) -> None:
        from PySide6.QtGui import QColor, QPainter
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#25282f"))
        if math.isfinite(self._value):
            frac = min(max((self._value - self._min) / (self._max - self._min), 0.0), 1.0)
            p.fillRect(0, 0, int(self.width() * frac), self.height(), QColor("#3a63d8"))
        p.end()


class ControlPanel(QWidget):
    tweaksChanged = Signal(object)
    gestureStarted = Signal()
    gestureEnded = Signal()
    undoRequested = Signal()
    redoRequested = Signal()
    resetRequested = Signal()
    bypassToggled = Signal(bool)
    gainMatchToggled = Signal(bool)

    def __init__(self) -> None:
        super().__init__()
        self._default_loudness = -14.0
        self._knobs: dict[str, Knob] = {}
        for field, (title, decimals, unit, default) in _KNOBS.items():
            lo, hi = KNOB_RANGES[field]
            knob = Knob(title, lo, hi, default, decimals, unit, *_SCROLL_STEPS[field])
            knob.valueChanged.connect(lambda _v: self._emit())
            knob.gestureStarted.connect(self.gestureStarted)
            knob.gestureEnded.connect(self.gestureEnded)
            self._knobs[field] = knob
        self.stereo_slider = QSlider(Qt.Horizontal)
        self.stereo_slider.setRange(int(KNOB_RANGES["stereo_pct"][0]), int(KNOB_RANGES["stereo_pct"][1]))
        self.stereo_label = QLabel("Style default")
        self.stereo_slider.valueChanged.connect(self._on_stereo)
        self.stereo_slider.sliderPressed.connect(self.gestureStarted)
        self.stereo_slider.sliderReleased.connect(self.gestureEnded)

        self.gain_match_button = QPushButton("Gain Match")
        self.bypass_button = QPushButton("Bypass")
        for b in (self.gain_match_button, self.bypass_button):
            b.setCheckable(True)
        self.undo_button, self.redo_button, self.reset_button = QPushButton("↶"), QPushButton("↷"), QPushButton("Reset")
        self.undo_button.setEnabled(False)
        self.redo_button.setEnabled(False)
        self.gain_match_button.toggled.connect(self.gainMatchToggled)
        self.bypass_button.toggled.connect(self.bypassToggled)
        self.undo_button.clicked.connect(self.undoRequested)
        self.redo_button.clicked.connect(self.redoRequested)
        self.reset_button.clicked.connect(self.resetRequested)

        self.spectrum = SpectrumView()
        self.lufs_meter = MeterBar("LUFS", -40.0, 0.0)
        self.peak_meter = MeterBar("dBTP", -40.0, 3.0)
        self._layout()

    def _group(self, title: str, *fields: str) -> QGroupBox:
        box = QGroupBox(title)
        row = QHBoxLayout(box)
        for f in fields:
            row.addWidget(self._knobs[f])
        return box

    def _layout(self) -> None:
        top = QHBoxLayout()
        for w in (self.gain_match_button, self.bypass_button):
            top.addWidget(w)
        top.addStretch()
        for w in (self.undo_button, self.redo_button, self.reset_button):
            top.addWidget(w)
        stereo = QGroupBox("STEREO FIELD")
        sl = QVBoxLayout(stereo)
        sl.addWidget(self.stereo_slider)
        ends = QHBoxLayout()
        ends.addWidget(QLabel("Focus"))
        ends.addStretch()
        ends.addWidget(self.stereo_label)
        ends.addStretch()
        ends.addWidget(QLabel("Wide"))
        sl.addLayout(ends)
        dynamics = self._group("DYNAMICS", "compression_pct", "character", "saturation")
        loud = self._group("LOUDNESS", "loudness_lufs")
        meters = QVBoxLayout()
        meters.addWidget(self.lufs_meter)
        meters.addWidget(self.peak_meter)
        loud.layout().addLayout(meters)
        grid = QGridLayout()
        grid.addWidget(self._group("EQUALIZER", "eq_low_db", "eq_mid_db", "eq_high_db"), 0, 0)
        grid.addWidget(self._group("PRESENCE", "presence_db"), 0, 1)
        grid.addWidget(self._group("DE-ESSER", "deess_amount_db", "deess_freq_hz"), 0, 2)
        grid.addWidget(loud, 0, 3, 2, 1)
        grid.addWidget(stereo, 1, 0)
        grid.addWidget(dynamics, 1, 1, 1, 2)
        root = QVBoxLayout(self)
        root.addLayout(top)
        root.addWidget(self.spectrum)
        root.addLayout(grid)

    # -- reading and writing the knobs -----------------------------------------------------------
    def knob(self, field: str) -> Knob:
        return self._knobs[field]

    def _current(self) -> Tweaks:
        values = {f: k.value() for f, k in self._knobs.items() if f != "loudness_lufs"}
        loudness = self._knobs["loudness_lufs"].value()
        values["loudness_lufs"] = None if abs(loudness - self._default_loudness) < 0.05 else loudness
        values["stereo_pct"] = float(self.stereo_slider.value())
        return dataclasses.replace(Tweaks(), **values)

    def _emit(self) -> None:
        self.tweaksChanged.emit(self._current())

    def _on_stereo(self, value: int) -> None:
        self.stereo_label.setText("Style default" if value == 0 else f"{abs(value)}% {'Wide' if value > 0 else 'Focus'}")
        self._emit()

    def set_default_loudness(self, lufs: float) -> None:
        """The Loudness knob's detent is the current global target (so it emits None while it sits there)."""
        self._default_loudness = lufs
        knob = self._knobs["loudness_lufs"]
        knob.default = lufs
        if abs(knob.value() - lufs) > 0.05 and not self._loudness_overridden:
            knob.setValue(lufs)

    _loudness_overridden = False

    def set_tweaks(self, tweaks: Tweaks) -> None:
        """Show these settings without sending any signal (used by undo and redo)."""
        for widget in (*self._knobs.values(), self.stereo_slider):
            widget.blockSignals(True)
        for f, k in self._knobs.items():
            value = getattr(tweaks, f)
            k.setValue(self._default_loudness if (f == "loudness_lufs" and value is None) else value)
        self._loudness_overridden = tweaks.loudness_lufs is not None
        self.stereo_slider.setValue(int(round(tweaks.stereo_pct)))
        self.stereo_label.setText("Style default" if tweaks.stereo_pct == 0 else
                                  f"{abs(int(round(tweaks.stereo_pct)))}% {'Wide' if tweaks.stereo_pct > 0 else 'Focus'}")
        for widget in (*self._knobs.values(), self.stereo_slider):
            widget.blockSignals(False)

    def set_history_state(self, can_undo: bool, can_redo: bool) -> None:
        self.undo_button.setEnabled(can_undo)
        self.redo_button.setEnabled(can_redo)

    def set_meters(self, reading: MeterReading) -> None:
        level = reading.short_term_lufs if math.isfinite(reading.short_term_lufs) else reading.momentary_lufs
        self.lufs_meter.set_value(level)
        self.peak_meter.set_value(reading.true_peak_dbtp)
        self.spectrum.set_curves(reading.spectrum_original, reading.spectrum_master)

    def set_enabled_for_playback(self, on: bool) -> None:
        self.bypass_button.setEnabled(on)
        self.gain_match_button.setEnabled(on)
