"""Master many files; one bad file never stops the rest."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from audora.audio import Audio, load_audio, output_path, save_mp3, save_wav
from audora.chain import MasterResult, MasterSettings, master
from audora.loudness import integrated_lufs
from audora.stream.tweaks import Tweaks, settings_tag

_FORMATS = {"wav": save_wav, "mp3": save_mp3}


@dataclass
class BatchItem:
    source: Path
    output: Path | None = None
    result: MasterResult | None = None
    error: str | None = None


def process_batch(paths: Sequence[Path], out_dir: Path, settings: MasterSettings,
                  fmt: str = "wav", reference: Audio | None = None,
                  progress: Callable[[int, int], None] | None = None) -> list[BatchItem]:
    fmt = fmt.lower().lstrip(".")
    if fmt not in _FORMATS:
        raise ValueError(f"Unknown export format {fmt!r}; choose one of {sorted(_FORMATS)}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = integrated_lufs(reference) if reference is not None else settings.target_lufs
    tag = settings_tag(settings.style, target, Tweaks())
    items: list[BatchItem] = []
    for done, path in enumerate(paths, start=1):
        item = BatchItem(source=Path(path))
        out = None
        try:
            result = master(load_audio(item.source), settings, reference)
            out = output_path(item.source, out_dir, fmt, tag)
            _FORMATS[fmt](result.audio, out)
            item.output, item.result = out, result
        except Exception as exc:                     # one bad file must not stop the batch
            item.error = str(exc) or type(exc).__name__
            if out is not None:
                out.unlink(missing_ok=True)          # never leave a half-written file behind
        items.append(item)
        if progress:
            progress(done, len(paths))
    return items
