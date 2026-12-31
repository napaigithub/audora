"""A rotary knob with a title and a value readout."""
from __future__ import annotations

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtWidgets import QDial, QLabel, QVBoxLayout, QWidget

_DRAG_PIXELS = 200          # drag this far up or down to go from one end to the other
_FINE_DRAG = 10             # holding Shift makes a drag this much finer
_WHEEL_IDLE_MS = 500        # scrolling that pauses this long is a finished adjustment


class _Dial(QDial):
    """A dial turned by dragging straight up or down (or right and left), or by scrolling."""

    def __init__(self, knob: "Knob") -> None:
        super().__init__()
        self._knob = knob
        self._drag_at = None          # where the pointer last was, while dragging
        self._drag_value = 0.0        # the dial position in fractions of a step
        self._wheel = 0.0             # part-notches not yet used
        self._in_scroll = False
        self._scrolling = QTimer(self)
        self._scrolling.setSingleShot(True)
        self._scrolling.timeout.connect(self._end_scrolling)
        self.setCursor(Qt.SizeVerCursor)
        self.setToolTip("Drag up or down, or scroll. Hold Shift for fine steps. Double-click to reset.")

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.LeftButton:
            return
        self._end_scrolling()
        self._drag_at, self._drag_value = event.position(), float(self.value())
        self.setSliderDown(True)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_at is None:
            return
        move = event.position() - self._drag_at
        self._drag_at = event.position()
        pixels = _DRAG_PIXELS * (_FINE_DRAG if event.modifiers() & Qt.ShiftModifier else 1)
        moved = self._drag_value + (move.x() - move.y()) / pixels * self.maximum()
        self._drag_value = min(max(moved, 0.0), float(self.maximum()))
        self.setValue(round(self._drag_value))

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._drag_at is not None:
            self._drag_at = None
            self.setSliderDown(False)

    def mouseDoubleClickEvent(self, event) -> None:
        self._knob.reset()

    def wheelEvent(self, event) -> None:
        event.accept()
        delta = event.angleDelta()
        self._wheel += (delta.y() or delta.x()) / 120      # some systems send Shift+scroll sideways
        notches = int(self._wheel)
        if not notches or self._drag_at is not None:
            return
        self._wheel -= notches
        if not self._in_scroll:
            self._in_scroll = True
            self._knob.gestureStarted.emit()                # one burst of scrolling = one undo step
        self._scrolling.start(_WHEEL_IDLE_MS)
        self._knob.nudge(notches, fine=bool(event.modifiers() & Qt.ShiftModifier))

    def leaveEvent(self, event: QEvent) -> None:
        self._end_scrolling()                               # before Undo or another track is clicked
        super().leaveEvent(event)

    def _end_scrolling(self) -> None:
        if self._in_scroll:
            self._in_scroll = False
            self._scrolling.stop()
            self._knob.gestureEnded.emit()


class Knob(QWidget):
    valueChanged = Signal(float)
    gestureStarted = Signal()
    gestureEnded = Signal()

    def __init__(self, title: str, minimum: float, maximum: float, default: float,
                 decimals: int = 1, unit: str = "", step: float | None = None,
                 fine: float | None = None) -> None:
        super().__init__()
        self.minimum, self.maximum, self.default = float(minimum), float(maximum), float(default)
        self._decimals, self._unit = decimals, unit
        resolution = 10.0 ** -decimals                        # the smallest change the readout shows
        self._steps = round((self.maximum - self.minimum) / resolution)
        self.step = step or max(resolution, round((self.maximum - self.minimum) / 50, decimals))
        self.fine = fine or resolution
        self._dial = _Dial(self)
        self._dial.setRange(0, self._steps)
        self._dial.setNotchesVisible(True)
        self._dial.setFixedSize(64, 64)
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
        return int(round((min(max(value, self.minimum), self.maximum) - self.minimum) / span * self._steps))

    def value(self) -> float:
        """The knob's value, at the precision it displays (one dial step each)."""
        span = self.maximum - self.minimum
        return round(self.minimum + self._dial.value() / self._steps * span, self._decimals) + 0.0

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

    def nudge(self, notches: int, fine: bool = False) -> None:
        """Move by whole scroll steps and tell everyone, if that changes the value."""
        before = self.value()
        self._dial.setValue(self._to_dial(before + notches * (self.fine if fine else self.step)))

    def reset(self) -> None:
        self.emit_value(self.default)

    def _on_dial(self, _steps: int) -> None:
        self._show()
        self.valueChanged.emit(self.value())
