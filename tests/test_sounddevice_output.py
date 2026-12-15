import sys
import types

import numpy as np
import pytest

from audora.play.output import SoundDeviceOutput, open_output


class PortAudioError(Exception):
    pass


class FakeStream:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs, self.started, self.closed = kwargs, False, False
        FakeStream.instances.append(self)

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def close(self):
        self.closed = True


def fake_sounddevice(devices=({"max_output_channels": 2},), reject_settings=False):
    def check_output_settings(**kwargs):
        if reject_settings:
            raise PortAudioError("Invalid sample rate")

    FakeStream.instances = []
    return types.SimpleNamespace(OutputStream=FakeStream, PortAudioError=PortAudioError,
                                 query_devices=lambda: list(devices),
                                 check_output_settings=check_output_settings)


def test_callback_fills_the_buffer_from_pull(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice())
    out = SoundDeviceOutput(44100, 2)
    out.start(lambda n: np.full((n, 2), 0.5, dtype=np.float32))
    stream = FakeStream.instances[0]
    assert stream.started and stream.kwargs["samplerate"] == 44100 and stream.kwargs["channels"] == 2
    outdata = np.zeros((512, 2), dtype=np.float32)
    stream.kwargs["callback"](outdata, 512, None, None)
    assert np.all(outdata == 0.5)


def test_short_pull_is_padded_with_silence(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice())
    out = SoundDeviceOutput(44100, 2)
    out.start(lambda n: np.ones((100, 2), dtype=np.float32))
    outdata = np.full((512, 2), 9.0, dtype=np.float32)
    FakeStream.instances[0].kwargs["callback"](outdata, 512, None, None)
    assert np.all(outdata[:100] == 1.0) and np.all(outdata[100:] == 0.0)


def test_stop_closes_the_stream(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice())
    out = SoundDeviceOutput(44100, 2)
    out.start(lambda n: np.zeros((n, 2), dtype=np.float32))
    out.stop()
    out.stop()                                            # a second stop does nothing
    assert FakeStream.instances[0].closed and not FakeStream.instances[0].started


def test_open_output_reports_a_missing_library(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", None)          # makes `import sounddevice` fail
    output, message = open_output(44100, 2)
    assert output is None and "audio" in message.lower() and "Traceback" not in message


def test_open_output_reports_no_device(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice(devices=({"max_output_channels": 0},)))
    assert open_output(44100, 2) == (None, "No audio output device was found")


def test_open_output_reports_a_stream_that_cannot_open(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice(reject_settings=True))
    output, message = open_output(96000, 2)
    assert output is None and "could not be opened" in message and "Invalid sample rate" in message


def test_open_output_success(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice())
    output, message = open_output(48000, 2)
    assert isinstance(output, SoundDeviceOutput) and message is None
    assert (output.sr, output.channels) == (48000, 2)
