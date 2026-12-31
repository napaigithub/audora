"""Undo and redo for one track's knob settings."""
from __future__ import annotations

from audora.stream.tweaks import Tweaks


class History:
    def __init__(self, initial: Tweaks, limit: int = 100) -> None:
        self._stack = [initial]
        self._index = 0
        self._limit = limit                       # the most undo steps kept
        self._in_gesture = False
        self._gesture_entry = False               # the current gesture has already added its one step

    @property
    def current(self) -> Tweaks:
        return self._stack[self._index]

    @property
    def can_undo(self) -> bool:
        return self._index > 0

    @property
    def can_redo(self) -> bool:
        return self._index < len(self._stack) - 1

    def begin_gesture(self) -> None:
        """Everything pushed until end_gesture (a knob drag) counts as one step."""
        self._in_gesture, self._gesture_entry = True, False

    def end_gesture(self) -> None:
        self._in_gesture, self._gesture_entry = False, False

    def push(self, tweaks: Tweaks) -> None:
        if self._in_gesture and self._gesture_entry:
            self._stack[self._index] = tweaks      # keep updating the gesture's single step
            return
        if tweaks == self.current:
            return
        del self._stack[self._index + 1:]          # a new edit discards the redo steps
        self._stack.append(tweaks)
        self._index += 1
        if len(self._stack) > self._limit + 1:
            self._stack.pop(0)
            self._index -= 1
        self._gesture_entry = self._in_gesture

    def undo(self) -> Tweaks:
        self._index = max(0, self._index - 1)
        return self.current

    def redo(self) -> Tweaks:
        self._index = min(len(self._stack) - 1, self._index + 1)
        return self.current
