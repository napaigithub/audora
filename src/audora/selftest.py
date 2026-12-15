"""`audora --selftest`: master a built-in signal with no window, and check the result.

Used by the Windows build to prove the packaged app really works (audio libraries bundled,
mastering meets its loudness and peak promises).
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from audora.audio import Audio, load_audio, save_wav
from audora.chain import MasterSettings, master


def _synthetic_song(seconds: float = 8.0, sr: int = 44100) -> Audio:
    rng = np.random.default_rng(1234)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    channels = []
    for _ in range(2):
        spec = np.fft.rfft(rng.standard_normal(n))
        f = np.fft.rfftfreq(n)
        f[0] = f[1]
        noise = np.fft.irfft(spec / np.sqrt(f), n)
        noise /= np.max(np.abs(noise))
        notes = sum(a * np.sin(2 * np.pi * hz * t) for hz, a in ((110.0, 0.4), (330.0, 0.3), (990.0, 0.2)))
        channels.append(0.5 * noise * (0.7 + 0.3 * np.sin(2 * np.pi * 0.3 * t)) + 0.3 * notes)
    x = np.stack(channels, axis=1)
    return Audio((x * 0.5 / np.max(np.abs(x))).astype(np.float32), sr)


def run_selftest() -> int:
    settings = MasterSettings()
    lines = ["AUDORA selftest"]
    ok = True

    def check(name: str, passed: bool, detail: str) -> None:
        nonlocal ok
        ok = ok and passed
        lines.append(f"  {'PASS' if passed else 'FAIL'}  {name}: {detail}")

    try:
        song = _synthetic_song()
        result = master(song, settings)
        after = result.after
        check("loudness", abs(after.loudness_lufs - settings.target_lufs) <= 0.3,
              f"{after.loudness_lufs:.2f} LUFS (target {settings.target_lufs:g})")
        check("true peak", after.true_peak_dbtp <= settings.ceiling_dbtp + 0.01,
              f"{after.true_peak_dbtp:.2f} dBTP (ceiling {settings.ceiling_dbtp:g})")
        check("finite output", bool(np.isfinite(result.audio.samples).all()), "no NaN or infinity")

        with tempfile.TemporaryDirectory() as tmp:       # exercises the bundled audio file library
            path = Path(tmp) / "selftest.wav"
            save_wav(result.audio, path)
            back = load_audio(path)
        check("wav round trip", back.sr == song.sr and back.samples.shape == result.audio.samples.shape,
              f"{back.sr} Hz, {back.samples.shape[0]} frames")

        try:
            from audora.ui import main_window  # noqa: F401  (imports Qt; opens no window)
            check("window libraries", True, "available")
        except ImportError as exc:
            check("window libraries", not getattr(sys, "frozen", False), f"unavailable ({exc})")
    except Exception as exc:                              # any crash is a failed self-test
        check("run", False, f"{type(exc).__name__}: {exc}")

    lines.append("RESULT: PASS" if ok else "RESULT: FAIL")
    report = "\n".join(lines)
    print(report)                                         # windowed builds have no console: harmless
    log = os.environ.get("AUDORA_SELFTEST_LOG")
    if log:
        Path(log).write_text(report + "\n", encoding="utf-8")
    return 0 if ok else 1
