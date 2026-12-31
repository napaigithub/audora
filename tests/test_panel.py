import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from audora.play.player import MeterReading
from audora.stream.tweaks import KNOB_RANGES, Tweaks
from audora.ui.knob import Knob
from audora.ui.panel import ControlPanel, MeterBar
from audora.ui.spectrum import SpectrumView


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def panel(qapp):
    p = ControlPanel()
    p.resize(900, 500)
    yield p
    p.close()


def _collect(signal):
    seen = []
    signal.connect(lambda *a: seen.append(a[0] if a else None))
    return seen


def test_knob_maps_range_and_resets_on_double_click(qapp):
    k = Knob("Low", -6.0, 6.0, 0.0, 1, "dB")
    seen = _collect(k.valueChanged)
    k.setValue(3.2)
    assert abs(k.value() - 3.2) < 0.05 and seen == []          # setValue does not emit
    k.reset()
    assert k.value() == 0.0 and seen == [0.0]
    k.setValue(-4.0)
    seen.clear()
    QTest.mouseDClick(k._dial, Qt.LeftButton)
    assert k.value() == 0.0 and seen and seen[-1] == 0.0
    assert (k.minimum, k.maximum) == (-6.0, 6.0) and "dB" in k.readout.text()


def test_knob_gesture_signals(qapp):
    k = Knob("Low", -6.0, 6.0, 0.0, 1, "dB")
    events = []
    k.gestureStarted.connect(lambda: events.append("start"))
    k.gestureEnded.connect(lambda: events.append("end"))
    k._dial.sliderPressed.emit()
    k._dial.sliderReleased.emit()
    assert events == ["start", "end"]


def test_every_tweaks_field_has_a_control_with_the_documented_range(panel):
    for field, (lo, hi) in KNOB_RANGES.items():
        if field == "stereo_pct":
            assert (panel.stereo_slider.minimum(), panel.stereo_slider.maximum()) == (lo, hi)
        else:
            knob = panel.knob(field)
            assert (knob.minimum, knob.maximum) == (lo, hi), field


def test_moving_a_knob_emits_the_whole_tweaks_value(panel):
    seen = _collect(panel.tweaksChanged)
    panel.knob("eq_low_db").emit_value(3.0)
    panel.knob("presence_db").emit_value(2.0)
    assert seen[0] == Tweaks(eq_low_db=3.0) and seen[1] == Tweaks(eq_low_db=3.0, presence_db=2.0)
    panel.stereo_slider.setValue(40)
    assert seen[-1].stereo_pct == 40.0


def test_set_tweaks_does_not_emit_but_shows_the_values(panel):
    seen = _collect(panel.tweaksChanged)
    panel.set_tweaks(Tweaks(eq_mid_db=-2.0, deess_freq_hz=5000.0, stereo_pct=-30.0))
    assert seen == []
    assert abs(panel.knob("eq_mid_db").value() + 2.0) < 0.05
    assert abs(panel.knob("deess_freq_hz").value() - 5000.0) < 5.0
    assert panel.stereo_slider.value() == -30


def test_loudness_knob_is_none_at_its_default(panel):
    panel.set_default_loudness(-14.0)
    seen = _collect(panel.tweaksChanged)
    panel.knob("loudness_lufs").emit_value(-14.0)
    assert seen[-1].loudness_lufs is None
    panel.knob("loudness_lufs").emit_value(-11.0)
    assert seen[-1].loudness_lufs == pytest.approx(-11.0, abs=0.06)
    panel.set_tweaks(Tweaks())
    assert abs(panel.knob("loudness_lufs").value() + 14.0) < 0.05


def test_stereo_slider_label(panel):
    for value, text in ((42, "42% Wide"), (-30, "30% Focus"), (0, "Style default")):
        panel.stereo_slider.setValue(value)
        assert panel.stereo_label.text() == text


def test_buttons_emit(panel):
    seen = {name: [] for name in ("undo", "redo", "reset", "bypass", "match")}
    panel.undoRequested.connect(lambda: seen["undo"].append(1))
    panel.redoRequested.connect(lambda: seen["redo"].append(1))
    panel.resetRequested.connect(lambda: seen["reset"].append(1))
    panel.bypassToggled.connect(lambda on: seen["bypass"].append(on))
    panel.gainMatchToggled.connect(lambda on: seen["match"].append(on))
    panel.set_enabled_for_playback(True)
    for b in (panel.undo_button, panel.redo_button, panel.reset_button):
        b.setEnabled(True)
        b.click()
    panel.bypass_button.click()
    panel.bypass_button.click()
    panel.gain_match_button.click()
    assert seen == {"undo": [1], "redo": [1], "reset": [1], "bypass": [True, False], "match": [True]}


def test_history_buttons_follow_the_history_state(panel):
    panel.set_history_state(can_undo=False, can_redo=True)
    assert not panel.undo_button.isEnabled() and panel.redo_button.isEnabled()


def test_meters_text(qapp):
    lufs, peak = MeterBar("LUFS", -40.0, 0.0), MeterBar("dBTP", -40.0, 3.0)
    lufs.set_value(-9.23)
    peak.set_value(-1.0)
    assert (lufs.text, peak.text) == ("-9.2 LUFS", "-1.0 dBTP")
    lufs.set_value(float("-inf"))
    assert lufs.text == "--"


def test_set_meters_updates_the_widgets_and_the_spectrum_paints(panel, qapp):
    freqs = np.geomspace(20, 20000, 96)
    reading = MeterReading(-9.0, -9.5, -1.0, 2.0, (freqs, -40 - 3 * np.log2(freqs / 20)),
                           (freqs, -45 - 3 * np.log2(freqs / 20)))
    panel.set_meters(reading)
    assert panel.lufs_meter.text == "-9.5 LUFS" and panel.peak_meter.text == "-1.0 dBTP"
    panel.show()
    qapp.processEvents()
    image = panel.spectrum.grab().toImage()
    assert not image.isNull() and image.width() > 50
    v = SpectrumView()
    v.resize(300, 120)
    v.set_curves((freqs, np.zeros(96)), (freqs, np.zeros(96)))
    assert not v.grab().toImage().isNull()


@pytest.mark.parametrize("target", [-30.0, -5.0])
def test_other_knobs_keep_a_custom_loudness_that_sits_at_the_edge(panel, target):
    """Review finding: the custom target allows -30..-5 but the knob stopped at -20..-6, so any other knob move
    sent the knob's pinned value as an override of the chosen loudness."""
    panel.set_default_loudness(target)
    seen = _collect(panel.tweaksChanged)
    panel.knob("presence_db").emit_value(2.0)
    assert seen[-1].presence_db == 2.0 and seen[-1].loudness_lufs is None


def _wheel(widget, notches=1.0, modifier=Qt.NoModifier):
    event = QWheelEvent(QPointF(20, 20), QPointF(20, 20), QPoint(), QPoint(0, int(120 * notches)),
                        Qt.NoButton, modifier, Qt.NoScrollPhase, False)
    QApplication.sendEvent(widget, event)


def _drag(widget, dy, modifier=Qt.NoModifier, release=True):
    def send(kind, y, button, buttons):
        QApplication.sendEvent(widget, QMouseEvent(kind, QPointF(20, y), QPointF(20, y), button, buttons, modifier))
    send(QEvent.MouseButtonPress, 30, Qt.LeftButton, Qt.LeftButton)
    send(QEvent.MouseMove, 30 + dy, Qt.NoButton, Qt.LeftButton)
    if release:
        send(QEvent.MouseButtonRelease, 30 + dy, Qt.LeftButton, Qt.NoButton)


def test_one_scroll_notch_is_a_step_you_can_see(qapp):
    k = Knob("Low", -6.0, 6.0, 0.0, 1, "dB", step=0.5, fine=0.1)
    seen = _collect(k.valueChanged)
    _wheel(k._dial)
    assert k.value() == 0.5 and seen == [0.5]
    _wheel(k._dial, -2)
    assert k.value() == -0.5
    _wheel(k._dial, 1, Qt.ShiftModifier)                        # Shift = fine
    assert k.value() == -0.4
    _wheel(k._dial, 0.5)                                        # touchpads send parts of a notch
    _wheel(k._dial, 0.5)
    assert k.value() == 0.1
    for _ in range(40):
        _wheel(k._dial)
    assert k.value() == 6.0


def test_scroll_steps_of_the_app_knobs_are_exact(panel):
    freq = panel.knob("deess_freq_hz")
    _wheel(freq._dial)
    assert freq.value() == 7250.0
    for field in KNOB_RANGES:
        if field != "stereo_pct":
            knob = panel.knob(field)
            start = knob.value()
            _wheel(knob._dial, -1 if start == knob.maximum else 1)
            assert abs(knob.value() - start) >= (knob.maximum - knob.minimum) / 60, field


def test_dragging_straight_up_or_down_turns_the_knob(qapp):
    k = Knob("Low", -6.0, 6.0, 0.0, 1, "dB")
    events = []
    k.gestureStarted.connect(lambda: events.append("start"))
    k.gestureEnded.connect(lambda: events.append("end"))
    _drag(k._dial, 0)
    assert k.value() == 0.0                                     # clicking does not make the value jump
    events.clear()
    _drag(k._dial, -50)                                         # up 50 px = a quarter of the range
    assert k.value() == 3.0 and events == ["start", "end"]
    _drag(k._dial, 100)
    assert k.value() == -3.0
    _drag(k._dial, -100, Qt.ShiftModifier)                      # Shift = ten times finer
    assert k.value() == -2.4


def test_a_burst_of_scrolling_is_one_undo_step(qapp):
    k = Knob("Low", -6.0, 6.0, 0.0, 1, "dB", step=0.5, fine=0.1)
    events = []
    k.gestureStarted.connect(lambda: events.append("start"))
    k.gestureEnded.connect(lambda: events.append("end"))
    _wheel(k._dial)
    _wheel(k._dial)
    assert events == ["start"]
    QApplication.sendEvent(k._dial, QEvent(QEvent.Leave))       # pointer moves away, e.g. to Undo
    assert events == ["start", "end"]
    _wheel(k._dial)
    QTest.qWait(700)                                            # or the scrolling simply stops
    assert events == ["start", "end", "start", "end"]
