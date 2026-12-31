"""Audio container and file input/output."""
from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

MIN_SAMPLE_RATE = 32000
MAX_SAMPLE_RATE = 96000


class AudioLoadError(ValueError):
    """The file could not be read or is not a supported kind of audio."""


@dataclass(frozen=True, eq=False)
class Audio:
    """Audio as float32 samples shaped (frames, channels), channels 1 or 2."""

    samples: np.ndarray
    sr: int

    def __post_init__(self) -> None:
        x = np.asarray(self.samples, dtype=np.float32)
        if x.ndim == 1:
            x = x[:, None]
        object.__setattr__(self, "samples", np.ascontiguousarray(x))

    @property
    def channels(self) -> int:
        return self.samples.shape[1]

    @property
    def frames(self) -> int:
        return self.samples.shape[0]

    @property
    def duration_s(self) -> float:
        return self.frames / self.sr

    def replace(self, samples: np.ndarray) -> "Audio":
        return Audio(samples, self.sr)


def load_audio(path: str | Path) -> Audio:
    path = Path(path)
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as exc:  # libsndfile raises several error types
        raise AudioLoadError(f"Cannot read {path.name}: {exc}") from exc
    if data.shape[1] > 2:
        raise AudioLoadError(
            f"Cannot read {path.name}: {data.shape[1]} channels (only mono or stereo)")
    if not MIN_SAMPLE_RATE <= sr <= MAX_SAMPLE_RATE:
        raise AudioLoadError(
            f"Cannot read {path.name}: sample rate {sr} Hz is outside "
            f"{MIN_SAMPLE_RATE}-{MAX_SAMPLE_RATE} Hz")
    return Audio(data, sr)


def save_wav(audio: Audio, path: str | Path, subtype: str = "PCM_24") -> None:
    sf.write(str(path), audio.samples, audio.sr, subtype=subtype, format="WAV")


def mp3_supported() -> bool:
    return "MP3" in sf.available_formats()


def _mp3_ready(audio: Audio) -> Audio:
    """MP3 supports at most 48 kHz: bring 88.2/96 kHz (and other high rates) down by resampling."""
    if audio.sr <= 48000:
        return audio
    target = 44100 if audio.sr % 44100 == 0 else 48000
    g = math.gcd(target, audio.sr)
    x = resample_poly(audio.samples.astype(np.float64), target // g, audio.sr // g, axis=0)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 0.999:
        x *= 0.999 / peak
    return Audio(x.astype(np.float32), target)


def save_mp3(audio: Audio, path: str | Path, bitrate_kbps: int = 320) -> None:
    audio = _mp3_ready(audio)
    path = Path(path)
    try:
        _write_mp3(audio, path, bitrate_kbps)
    except Exception:
        path.unlink(missing_ok=True)                  # never leave a half-written file behind
        raise


def _write_mp3(audio: Audio, path: Path, bitrate_kbps: int) -> None:
    if mp3_supported():
        with sf.SoundFile(str(path), "w", samplerate=audio.sr, channels=audio.channels,
                          format="MP3", bitrate_mode="CONSTANT",
                          compression_level=_mp3_level(bitrate_kbps)) as f:
            f.write(audio.samples)
        return
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("MP3 export needs an MP3-capable libsndfile or ffmpeg on PATH")
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "in.wav"
        save_wav(audio, wav)
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(wav),
                        "-b:a", f"{bitrate_kbps}k", str(path)], check=True)


def _mp3_level(bitrate_kbps: int) -> float:
    """Map a CBR bitrate onto libsndfile's 0 (best) .. 1 (smallest) compression level."""
    return float(np.clip((320 - bitrate_kbps) / (320 - 32), 0.0, 1.0))


def output_path(src: Path, out_dir: Path, ext: str, tag: str = "") -> Path:
    """`<stem>_audora<tag>.<ext>` in out_dir, numbered `_2`, `_3`... if taken. Never the source."""
    ext = ext.lstrip(".")
    src = Path(src)
    candidate = Path(out_dir) / f"{src.stem}_audora{tag}.{ext}"
    n = 2
    while candidate.exists() or candidate == src:
        candidate = Path(out_dir) / f"{src.stem}_audora{tag}_{n}.{ext}"
        n += 1
    return candidate
