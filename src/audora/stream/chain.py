"""The streaming mastering chain: one object that turns a stream of audio into mastered audio."""
from __future__ import annotations

import dataclasses
import threading
from typing import Callable, Sequence

import numpy as np

from audora.audio import Audio
from audora.dsp.dynamics import BandComp
from audora.stream.compressor import StreamMultibandCompressor
from audora.stream.core import QUANTUM, Ramp
from audora.stream.deharsh import StreamDeHarsh
from audora.stream.eq import StreamEQ
from audora.stream.limiter import StreamLimiter
from audora.stream.plan import TrackPlan
from audora.stream.saturation import StreamSaturation
from audora.stream.stereo import StreamStereo
from audora.stream.tweaks import StageParams, Tweaks, params_for

_GAIN_RAMP_S = 0.100


def comp_bands_for(plan: TrackPlan, params: StageParams, makeups: Sequence[float]) -> list[BandComp]:
    """The three compressor bands for a set of knob settings: ratio, times and make-up applied."""
    ratio = 1.0 + (plan.style.comp_ratio - 1.0) * params.comp_strength
    return [dataclasses.replace(b, ratio=ratio, attack_ms=b.attack_ms * params.attack_scale,
                                release_ms=b.release_ms * params.release_scale, makeup_db=m)
            for b, m in zip(plan.comp_bands, makeups)]


class StreamChain:
    """EQ -> 3-band compressor -> de-harsh -> de-esser -> saturation -> stereo -> gain -> limiter."""

    def __init__(self, plan: TrackPlan, tweaks: Tweaks = Tweaks(), gain_db: float = 0.0,
                 makeups_db: Sequence[float] = (0.0, 0.0, 0.0)) -> None:
        self.plan = plan
        sr, ch = plan.sr, plan.channels
        self._lock = threading.Lock()
        self._pending_tweaks: Tweaks | None = None
        self._tweaks = tweaks
        self._makeups = tuple(float(m) for m in makeups_db)
        params = self._params(tweaks)
        self._eq = StreamEQ(sr, ch, list(plan.eq_bands) + list(params.manual_eq))
        self._comp = StreamMultibandCompressor(sr, ch, self._comp_bands(params))
        self._deharsh = StreamDeHarsh(sr, ch, max_cut_db=plan.deharsh_cut_db)
        self._deess = StreamDeHarsh(sr, ch, band_hz=params.deess_band_hz, max_cut_db=params.deess_cut_db)
        self._sat = StreamSaturation(sr, ch, params.saturation)
        self._stereo = StreamStereo(sr, ch, params.width)
        self._gain = Ramp(gain_db, int(round(_GAIN_RAMP_S * sr)))
        self._limiter = StreamLimiter(sr, ch, plan.settings.ceiling_dbtp)
        self.latency = QUANTUM - 1 + self._sat.latency + self._limiter.latency
        self._in = np.zeros((0, ch))
        self._out = np.zeros((QUANTUM - 1, ch))       # primed so every call can return exactly n frames

    # -- parameters ---------------------------------------------------------------------------
    def _params(self, tweaks: Tweaks) -> StageParams:
        p = self.plan
        return params_for(p.style, p.settings, p.comp_strength, tweaks, p.sr)

    def _comp_bands(self, params: StageParams):
        return comp_bands_for(self.plan, params, self._makeups)

    def set_tweaks(self, tweaks: Tweaks) -> None:
        """Safe to call from another thread; takes effect at the next block, ramped."""
        with self._lock:
            self._pending_tweaks = tweaks

    def set_gain_db(self, gain_db: float) -> None:
        with self._lock:
            self._gain.set(gain_db)

    def set_makeups_db(self, makeups: Sequence[float]) -> None:
        with self._lock:
            self._makeups = tuple(float(m) for m in makeups)
            self._comp.set_bands(self._comp_bands(self._params(self._tweaks)))

    def _apply_pending(self) -> None:
        with self._lock:
            tweaks, self._pending_tweaks = self._pending_tweaks, None
        if tweaks is None:
            return
        self._tweaks = tweaks
        params = self._params(tweaks)
        self._eq.set_gains([b.gain_db for b in self.plan.eq_bands] + [b.gain_db for b in params.manual_eq])
        self._comp.set_bands(self._comp_bands(params))
        self._deess.set_max_cut_db(params.deess_cut_db)
        self._deess.set_band(*params.deess_band_hz)
        self._sat.set_amount(params.saturation)
        self._stereo.set_width(params.width)

    # -- processing ---------------------------------------------------------------------------
    @property
    def max_gain_reduction_db(self) -> float:
        return self._limiter.max_gain_reduction_db

    def reset_stats(self) -> None:
        self._limiter.reset_stats()

    def reset(self) -> None:
        for stage in (self._eq, self._comp, self._deharsh, self._deess, self._sat, self._stereo, self._limiter):
            stage.reset()
        self._in = np.zeros((0, self.plan.channels))
        self._out = np.zeros((QUANTUM - 1, self.plan.channels))

    def _run(self, x: np.ndarray) -> np.ndarray:
        self._apply_pending()
        n = x.shape[0]
        y = self._eq.process(x)
        y = self._comp.process(y)
        y = self._deharsh.process(y)
        y = self._deess.process(y)
        y = self._sat.process(y)
        y = self._stereo.process(y)
        with self._lock:
            gain = self._gain.take(n)
        y = y * (10.0 ** (gain / 20.0))[:, None]
        return self._limiter.process(y)

    def process(self, block: np.ndarray) -> np.ndarray:
        """Any number of frames in (float32 or float64), the same number out, delayed by `latency`."""
        n = block.shape[0]
        self._in = np.vstack([self._in, np.asarray(block, dtype=np.float64)])
        whole = self._in.shape[0] // QUANTUM * QUANTUM
        if whole:
            todo, self._in = self._in[:whole], self._in[whole:]
            self._out = np.vstack([self._out, self._run(todo)])
        out, self._out = self._out[:n], self._out[n:]
        return out.astype(np.float32)


def render_chain(chain: StreamChain, audio: Audio, chunk: int = 4096,
                 progress: Callable[[int, int], None] | None = None,
                 cancel: Callable[[], bool] | None = None) -> Audio:
    """Run a whole track through the chain as fast as possible. Same length as the input, aligned."""
    x = audio.samples
    pieces, done = [], 0
    for i in range(0, audio.frames, chunk):
        if cancel is not None and cancel():
            break
        pieces.append(chain.process(x[i:i + chunk]))
        done = min(i + chunk, audio.frames)
        if progress:
            progress(done, audio.frames)
    zeros = np.zeros((chain.latency, x.shape[1]), dtype=np.float32)
    for i in range(0, chain.latency, chunk):
        pieces.append(chain.process(zeros[i:i + chunk]))
    y = np.vstack(pieces)[chain.latency:chain.latency + done] if pieces else np.zeros((0, x.shape[1]), np.float32)
    return audio.replace(y)
