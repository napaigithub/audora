"""The live player: renders the song through the stream chain ahead of the sound card, and lets the
knobs, the transport and the bypass be changed while it plays."""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass

import numpy as np

from audora.audio import Audio
from audora.loudness import true_peak_dbtp
from audora.play.meters import StreamLoudness, spectrum_curve
from audora.play.output import AudioOutput
from audora.play.ring import RingBuffer
from audora.stream.chain import StreamChain
from audora.stream.core import Ramp
from audora.stream.render import PreparedTrack
from audora.stream.tweaks import Tweaks

LIVE_BUFFER_MS = 200.0           # audio rendered ahead of the sound card; raise it if playback crackles
_PREROLL_S = 0.3                 # after a seek, the chain warms up on this much audio before the target
_CROSSFADE_S = 0.020
_TAIL = 4096                     # frames kept for the spectrum and peak displays
_SWITCH_INTERVAL_S = 0.0002      # Python hands the interpreter lock to another thread this often


@dataclass(frozen=True)
class MeterReading:
    momentary_lufs: float
    short_term_lufs: float
    true_peak_dbtp: float
    gain_reduction_db: float
    spectrum_master: tuple[np.ndarray, np.ndarray]
    spectrum_original: tuple[np.ndarray, np.ndarray]


class LivePlayer:
    def __init__(self, audio: Audio, prepared: PreparedTrack, output: AudioOutput,
                 block: int = 2048, buffer_ms: float = LIVE_BUFFER_MS) -> None:
        # The render thread re-acquires Python's global lock dozens of times per block (after every
        # NumPy call). With the default 5 ms switch interval a busy window thread would make each
        # re-acquisition wait up to 5 ms and starve the sound card, so switch much more often
        # (and render 2048-frame blocks to halve the number of NumPy calls per second).
        sys.setswitchinterval(min(sys.getswitchinterval(), _SWITCH_INTERVAL_S))
        self._audio, self._prepared, self._output = audio, prepared, output
        self.sr, self._channels, self._frames = audio.sr, audio.channels, audio.frames
        self.duration_s = audio.frames / audio.sr
        self._block = block
        self._fill = int(buffer_ms * 1e-3 * audio.sr)
        self._ring = RingBuffer(audio.channels, self._fill + 3 * block)
        self._chain = StreamChain(prepared.plan, prepared.tweaks, prepared.gain_db, prepared.makeups_db)
        self._loud = StreamLoudness(audio.sr, audio.channels)
        self._bypass = Ramp(0.0, int(round(_CROSSFADE_S * audio.sr)))
        self._gain_match = False
        self._match_gain = self._match_for(prepared.tweaks)
        self._gain_db = prepared.gain_db
        self._target_lufs = self._target_for(prepared.tweaks)
        self._tail_master = np.zeros((_TAIL, audio.channels), dtype=np.float32)
        self._tail_original = np.zeros((_TAIL, audio.channels), dtype=np.float32)
        self._lock = threading.RLock()
        self._mailbox: list[tuple] = []
        self._closed = threading.Event()
        self.state = "stopped"
        self.underruns = 0
        self._primed = False
        self._epoch = 0
        self._out_frame = 0                       # the source frame the next played sample belongs to
        self._eof = False
        self._seek_request: int | None = 0        # the render thread starts the stream at frame 0
        self._thread = threading.Thread(target=self._run, name="audora-render", daemon=True)
        self._thread.start()
        try:
            output.start(self._pull)
        except BaseException:
            self._closed.set()                    # no render thread may outlive a player that never started
            self._thread.join(timeout=2.0)
            raise

    # -- transport (any thread) ------------------------------------------------------------------
    @property
    def position_s(self) -> float:
        return min(self._out_frame, self._frames) / self.sr

    @property
    def buffered_frames(self) -> int:
        return self._ring.available

    def play(self) -> None:
        with self._lock:
            if self.state == "ended":
                self._seek_locked(0)
            self.state = "playing"

    def pause(self) -> None:
        with self._lock:
            if self.state == "playing":
                self.state = "paused"

    def seek(self, seconds: float) -> None:
        with self._lock:
            self._seek_locked(int(round(min(max(seconds, 0.0), self.duration_s) * self.sr)))

    def _seek_locked(self, frame: int) -> None:
        frame = min(max(frame, 0), self._frames)
        self._ring.clear()
        self._epoch += 1
        self._seek_request = frame
        self._out_frame = frame
        self._primed = False
        self._eof = frame >= self._frames
        if self._eof:
            self.state = "ended"
        elif self.state == "ended":
            self.state = "paused"                 # sought back into the song: Play continues from there

    # -- knobs, bypass (any thread; applied by the render thread) ---------------------------------
    def set_tweaks(self, tweaks: Tweaks, prepared: PreparedTrack | None = None) -> None:
        with self._lock:
            self._mailbox.append(("tweaks", tweaks, prepared))

    def set_bypass(self, on: bool) -> None:
        with self._lock:
            self._mailbox.append(("bypass", bool(on)))

    def set_gain_match(self, on: bool) -> None:
        with self._lock:
            self._mailbox.append(("match", bool(on)))

    def _target_for(self, tweaks: Tweaks) -> float:
        return tweaks.loudness_lufs if tweaks.loudness_lufs is not None else self._prepared.plan.target_lufs

    def _match_for(self, tweaks: Tweaks) -> float:
        return 10.0 ** ((self._target_for(tweaks) - self._prepared.plan.before.loudness_lufs) / 20.0)

    # -- meters ---------------------------------------------------------------------------------
    def meters(self) -> MeterReading:
        with self._lock:
            master, original = self._tail_master.copy(), self._tail_original.copy()
        reduction = self._chain.max_gain_reduction_db
        self._chain.reset_stats()
        return MeterReading(
            momentary_lufs=self._loud.momentary_lufs, short_term_lufs=self._loud.short_term_lufs,
            true_peak_dbtp=true_peak_dbtp(Audio(master, self.sr)), gain_reduction_db=reduction,
            spectrum_master=spectrum_curve(master, self.sr), spectrum_original=spectrum_curve(original, self.sr))

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        self._output.stop()
        self._thread.join(timeout=2.0)

    # -- the sound card side ----------------------------------------------------------------------
    def _pull(self, n: int) -> np.ndarray:
        silence = np.zeros((n, self._channels), dtype=np.float32)
        with self._lock:
            if self.state != "playing":
                return silence
            data = self._ring.read(n)
            if data is not None:
                self._primed = True
                self._out_frame += n
                return data
            avail = self._ring.available
            if self._eof:                                  # the end of the song: play what is left
                if avail:
                    silence[:avail] = self._ring.read(avail)
                    self._out_frame += avail
                self.state = "ended"
                return silence
            if self._primed:
                self.underruns += 1
            return silence

    # -- the render thread ------------------------------------------------------------------------
    def _run(self) -> None:
        while not self._closed.is_set():
            self._apply_requests()
            with self._lock:
                idle = (self.state != "playing" or self._eof or self._ring.available >= self._fill)
            if idle:
                time.sleep(0.002)
                continue
            self._render_block()

    def _apply_requests(self) -> None:
        with self._lock:
            mail, self._mailbox = self._mailbox, []
            seek, self._seek_request = self._seek_request, None
            epoch = self._epoch                   # the epoch this seek belongs to (a later seek bumps it again)
        for item in mail:
            if item[0] == "tweaks":
                _, tweaks, prepared = item
                self._chain.set_tweaks(tweaks)
                target = self._target_for(tweaks)
                if prepared is not None:
                    self._gain_db = prepared.gain_db
                    self._chain.set_makeups_db(prepared.makeups_db)
                else:           # nothing recalculated yet: move the gain with the Loudness knob right away
                    self._gain_db += target - self._target_lufs
                self._target_lufs = target
                self._chain.set_gain_db(self._gain_db)
                self._match_gain = self._match_for(tweaks)
            elif item[0] == "bypass":
                self._bypass.set(1.0 if item[1] else 0.0)
            elif item[0] == "match":
                self._gain_match = item[1]
        if seek is not None:
            start = max(0, seek - int(_PREROLL_S * self.sr))
            self._chain.reset()
            self._loud.reset()
            self._feed_pos = start
            self._drop = (seek - start) + self._chain.latency      # warm-up output that is not played
            self._emit_left = self._frames - seek
            self._src_pos = seek
            self._render_epoch = epoch

    def _render_block(self) -> None:
        epoch, block = self._render_epoch, self._block
        pos = self._feed_pos
        x = self._audio.samples[pos:pos + block]
        if len(x) < block:                                            # past the end: flush with silence
            x = np.vstack([x, np.zeros((block - len(x), self._channels), dtype=np.float32)])
        self._feed_pos = pos + block
        y = self._chain.process(x)
        dropped = min(self._drop, len(y))
        self._drop -= dropped
        y = y[dropped:]
        y = y[:self._emit_left]
        self._emit_left -= len(y)
        if len(y):
            src = self._src_pos
            self._src_pos += len(y)
            original = self._audio.samples[src:src + len(y)]
            mixed = y
            w = self._bypass.take(len(y))
            if w.any():
                heard = original * self._match_gain if self._gain_match else original
                mixed = y * (1.0 - w)[:, None] + heard * w[:, None]
            out = np.clip(mixed, -1.0, 1.0).astype(np.float32)
            self._loud.process(y)
            with self._lock:
                if epoch == self._epoch:
                    self._ring.write(out)
                    self._tail_master = np.vstack([self._tail_master, y])[-_TAIL:]
                    self._tail_original = np.vstack([self._tail_original, original])[-_TAIL:]
        if self._emit_left <= 0:
            with self._lock:
                if epoch == self._epoch:
                    self._eof = True
