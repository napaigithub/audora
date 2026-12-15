"""Where the sound goes. A real sound card is added in a later task; FakeOutput stands in for tests."""
from __future__ import annotations

from typing import Callable, Protocol

import numpy as np


class AudioOutput(Protocol):
    sr: int
    channels: int

    def start(self, pull: Callable[[int], np.ndarray]) -> None: ...   # pull(n) -> (n, channels) float32, never blocks

    def stop(self) -> None: ...


class FakeOutput:
    """A sound card that plays when you ask it to: read(n) is what a real card would have played."""

    def __init__(self, sr: int, channels: int) -> None:
        self.sr, self.channels = sr, channels
        self._pull: Callable[[int], np.ndarray] | None = None

    def start(self, pull: Callable[[int], np.ndarray]) -> None:
        self._pull = pull

    def stop(self) -> None:
        self._pull = None

    def read(self, frames: int) -> np.ndarray:
        if self._pull is None:
            return np.zeros((frames, self.channels), dtype=np.float32)
        return self._pull(frames)
