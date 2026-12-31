from audora.stream.tweaks import Tweaks
from audora.ui.history import History

A, B, C = Tweaks(eq_low_db=1.0), Tweaks(eq_low_db=2.0), Tweaks(eq_low_db=3.0)


def test_history_undo_redo():
    h = History(Tweaks())
    assert not h.can_undo and not h.can_redo and h.current == Tweaks()
    for t in (A, B, C):
        h.push(t)
    assert h.undo() == B and h.undo() == A and h.can_redo
    assert h.redo() == B and h.current == B
    h.push(Tweaks(eq_mid_db=5.0))                       # a new edit after an undo discards the redo steps
    assert not h.can_redo and h.undo() == B
    h.undo()
    h.undo()
    assert h.undo() == Tweaks() and not h.can_undo      # undo at the start stays at the initial value


def test_a_gesture_is_one_step():
    h = History(Tweaks())
    h.push(A)
    h.begin_gesture()
    for i in range(20):
        h.push(Tweaks(eq_low_db=1.0 + i * 0.1, presence_db=2.0))
    h.end_gesture()
    assert h.current == Tweaks(eq_low_db=1.0 + 19 * 0.1, presence_db=2.0)
    assert h.undo() == A and h.undo() == Tweaks() and not h.can_undo


def test_history_limit():
    h = History(Tweaks(), limit=100)
    for i in range(150):
        h.push(Tweaks(eq_low_db=(i % 12) - 6.0, eq_mid_db=float(i % 7)))
    steps = 0
    while h.can_undo:
        h.undo()
        steps += 1
    assert steps <= 100


def test_pushing_the_same_value_adds_no_step():
    h = History(Tweaks())
    h.push(A)
    h.push(A)
    assert h.undo() == Tweaks() and not h.can_undo
