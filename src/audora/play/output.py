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


class SoundDeviceOutput:
    """The computer's sound card, through the PortAudio library (the `sounddevice` package)."""

    def __init__(self, sr: int, channels: int, device: int | str | None = None) -> None:
        self.sr, self.channels, self._device = sr, channels, device
        self._stream = None

    def start(self, pull: Callable[[int], np.ndarray]) -> None:
        import sounddevice as sd

        def callback(outdata, frames, time_info, status) -> None:
            data = pull(frames)
            n = min(len(data), frames)
            outdata[:n] = data[:n]
            if n < frames:
                outdata[n:] = 0.0

        self._stream = sd.OutputStream(samplerate=self.sr, channels=self.channels, dtype="float32",
                                       blocksize=0, device=self._device, callback=callback)
        self._stream.start()

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.stop()
            stream.close()


def open_output(sr: int, channels: int) -> tuple[AudioOutput | None, str | None]:
    """A sound-card output, or (None, a plain-language reason). Never raises."""
    try:
        import sounddevice as sd
    except Exception as exc:                       # missing package, or PortAudio itself not found
        return None, f"Audio output is not available: the audio library could not be loaded ({exc})"
    try:
        has_output = any(d["max_output_channels"] > 0 for d in sd.query_devices())
    except Exception as exc:
        return None, f"Audio output is not available: the sound devices could not be listed ({exc})"
    if not has_output:
        return None, "No audio output device was found"
    try:
        sd.check_output_settings(samplerate=sr, channels=channels)
    except Exception as exc:
        return None, f"The audio output could not be opened: {exc}"
    return SoundDeviceOutput(sr, channels), None
