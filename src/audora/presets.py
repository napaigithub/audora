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


# Ready-made starting points for common genres (tune by ear). The knobs keep their neutral loudness:
# each preset's loudness is the app-wide choice.
GENRE_PRESETS = (
    Preset("Pop", "balanced", -11.0, Tweaks(eq_low_db=0.5, eq_high_db=1.0, presence_db=1.0,
                                            deess_amount_db=2.0, stereo_pct=10, compression_pct=15)),
    Preset("Rock", "balanced", -11.0, Tweaks(eq_low_db=1.0, eq_mid_db=0.5, presence_db=1.0,
                                             compression_pct=20, character=0.3, saturation=0.2)),
    Preset("Hip-hop / Trap", "warm", -9.0, Tweaks(eq_low_db=2.0, eq_mid_db=-0.5, eq_high_db=0.5,
                                                  compression_pct=20, character=0.3)),
    Preset("EDM", "open", -9.0, Tweaks(eq_low_db=1.5, eq_high_db=1.0, stereo_pct=20, compression_pct=25)),
    Preset("R&B", "warm", -11.0, Tweaks(eq_low_db=1.0, presence_db=0.5, deess_amount_db=2.0,
                                        compression_pct=10, character=-0.2, saturation=0.1)),
    Preset("Country", "balanced", -11.0, Tweaks(eq_mid_db=0.5, eq_high_db=0.5, presence_db=1.5,
                                                deess_amount_db=1.5, compression_pct=5)),
    Preset("Acoustic", "open", -14.0, Tweaks(eq_high_db=0.5, presence_db=0.5, compression_pct=-30,
                                             character=-0.3)),
    Preset("Lo-fi", "warm", -14.0, Tweaks(eq_low_db=1.0, eq_high_db=-2.0, stereo_pct=-10, saturation=0.4)),
)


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
