"""The spectrum display: the original in grey and the master in colour, on a log frequency axis."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

_RANGE_DB = 70.0


class SpectrumView(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(110)
        self._original: tuple[np.ndarray, np.ndarray] | None = None
        self._master: tuple[np.ndarray, np.ndarray] | None = None

    def set_curves(self, original: tuple[np.ndarray, np.ndarray], master: tuple[np.ndarray, np.ndarray]) -> None:
        self._original, self._master = original, master
        self.update()

    def _polygon(self, curve, top: float, close: bool) -> QPolygonF:
        freqs, db = curve
        w, h = self.width(), self.height()
        x = (np.log10(freqs) - np.log10(20.0)) / (np.log10(20000.0) - np.log10(20.0)) * (w - 1)
        y = np.clip((top - db) / _RANGE_DB, 0.0, 1.0) * (h - 1)
        points = [QPointF(float(a), float(b)) for a, b in zip(x, y)]
        if close:
            points += [QPointF(float(x[-1]), h - 1.0), QPointF(float(x[0]), h - 1.0)]
        return QPolygonF(points)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#1a1c21"))
        if self._master is not None and self._original is not None:
            top = float(max(np.max(self._master[1]), np.max(self._original[1]))) + 3.0
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(QPen(QColor("#7b8090"), 1.2))
            p.drawPolyline(self._polygon(self._original, top, close=False))
            fill = QColor("#38d1c0")
            fill.setAlpha(110)
            p.setBrush(fill)
            p.setPen(QPen(QColor("#38d1c0"), 1.4))
            p.drawPolygon(self._polygon(self._master, top, close=True))
        p.setPen(QColor("#5b6070"))
        for hz in (50, 100, 500, 1000, 5000, 10000):
            x = (np.log10(hz) - np.log10(20.0)) / (np.log10(20000.0) - np.log10(20.0)) * (self.width() - 1)
            p.drawText(int(x) - 12, self.height() - 4, f"{hz // 1000}k" if hz >= 1000 else str(hz))
        p.end()
