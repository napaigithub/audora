"""Saved presets: a style, a loudness and the knob positions, one small JSON file each."""
from __future__ import annotations

import dataclasses
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from audora.stream.tweaks import Tweaks
from audora.styles import STYLES


@dataclass(frozen=True)
class Preset:
    name: str
    style: str
    target_lufs: float
    tweaks: Tweaks


def default_folder() -> Path:
    base = os.environ.get("APPDATA")                    # Windows: the user's roaming profile
    return Path(base) / "AUDORA" / "presets" if base else Path.home() / ".audora" / "presets"


def _file_name(name: str) -> str:
    safe = re.sub(r"[^\w\- ]+", "_", name).strip(" _") or "preset"
    return f"{safe[:80]}.json"


def save_preset(name: str, style: str, target_lufs: float, tweaks: Tweaks, folder: Path) -> Path:
    """Write (or replace) the preset called `name`. Returns the file."""
    name = name.strip()
    if not name:
        raise ValueError("Give the preset a name")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / _file_name(name)
    data = {"name": name, "style": style, "target_lufs": float(target_lufs),
            "tweaks": dataclasses.asdict(tweaks)}
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def load_preset(path: Path) -> Preset:
    """Read a preset file. Raises ValueError when it is not a usable preset."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        name, style = str(data["name"]), str(data["style"])
        target = float(data["target_lufs"])
        fields = {f.name for f in dataclasses.fields(Tweaks)}
        tweaks = Tweaks(**{k: v for k, v in data.get("tweaks", {}).items() if k in fields}).clamped()
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"{Path(path).name} is not a usable preset") from exc
    if style not in STYLES:
        raise ValueError(f"{Path(path).name}: unknown style {style!r}")
    return Preset(name, style, target, tweaks)


def list_presets(folder: Path) -> list[tuple[str, Path]]:
    """(name, file) of every usable preset, sorted by name. Damaged files are skipped."""
    found = []
    for path in Path(folder).glob("*.json") if Path(folder).is_dir() else []:
        try:
            found.append((load_preset(path).name, path))
        except ValueError:
            continue
    return sorted(found, key=lambda item: item[0].lower())
