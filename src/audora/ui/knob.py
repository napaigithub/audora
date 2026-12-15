"""A rotary knob with a title and a value readout."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QDial, QLabel, QVBoxLayout, QWidget

_STEPS = 1000


class _Dial(QDial):
    def __init__(self, knob: "Knob") -> None:
        super().__init__()
        self._knob = knob

    def mouseDoubleClickEvent(self, event) -> None:
        self._knob.reset()


class Knob(QWidget):
    valueChanged = Signal(float)
    gestureStarted = Signal()
    gestureEnded = Signal()

    def __init__(self, title: str, minimum: float, maximum: float, default: float,
                 decimals: int = 1, unit: str = "") -> None:
        super().__init__()
        self.minimum, self.maximum, self.default = float(minimum), float(maximum), float(default)
        self._decimals, self._unit = decimals, unit
        self._dial = _Dial(self)
        self._dial.setRange(0, _STEPS)
        self._dial.setNotchesVisible(True)
        self._dial.setFixedSize(54, 54)
        self.title = QLabel(title)
        self.title.setAlignment(Qt.AlignCenter)
        self.readout = QLabel()
        self.readout.setAlignment(Qt.AlignCenter)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)
        layout.addWidget(self._dial, alignment=Qt.AlignCenter)
        layout.addWidget(self.title)
        layout.addWidget(self.readout)
        self._dial.valueChanged.connect(self._on_dial)
        self._dial.sliderPressed.connect(self.gestureStarted)
        self._dial.sliderReleased.connect(self.gestureEnded)
        self.setValue(self.default)

    def _to_dial(self, value: float) -> int:
        span = self.maximum - self.minimum
        return int(round((min(max(value, self.minimum), self.maximum) - self.minimum) / span * _STEPS))

    def value(self) -> float:
        """The knob's value, rounded to the precision it displays (the dial itself moves in 1000 steps)."""
        return round(self.minimum + self._dial.value() / _STEPS * (self.maximum - self.minimum), self._decimals)

    def _show(self) -> None:
        self.readout.setText(f"{self.value():.{self._decimals}f} {self._unit}".strip())

    def setValue(self, value: float) -> None:
        """Move the knob without telling anyone."""
        self._dial.blockSignals(True)
        self._dial.setValue(self._to_dial(value))
        self._dial.blockSignals(False)
        self._show()

    def emit_value(self, value: float) -> None:
        """Move the knob as if the user had, and tell everyone (even if it did not move)."""
        self.setValue(value)
        self.valueChanged.emit(self.value())

    def reset(self) -> None:
        self.emit_value(self.default)

    def _on_dial(self, _steps: int) -> None:
        self._show()
        self.valueChanged.emit(self.value())
