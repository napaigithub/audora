"""Qt-free application logic behind the AUDORA window (so it can be tested headless)."""
from __future__ import annotations

import dataclasses
import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from audora.analysis import Analysis, analyze
from audora.audio import Audio, load_audio, output_path, save_mp3, save_wav
from audora.loudness import integrated_lufs
from audora.chain import MasterSettings, master
from audora.stream.render import EXCERPT_SECONDS, PreparedTrack, prepare_track, refresh as refresh_prepared
from audora.stream.tweaks import Tweaks, settings_tag
from audora.styles import STYLES
from audora.ui.history import History

_FORMATS = ("wav", "mp3")


@dataclass
class TrackItem:
    path: Path
    analysis: Analysis | None = None          # measurements of the original
    after: Analysis | None = None             # measurements of the master, once mastered
    warnings: list[str] = field(default_factory=list)
    mastered_path: Path | None = None         # lossless float WAV in the spill folder
    error: str | None = None
    tweaks: Tweaks = field(default_factory=Tweaks)            # this track's knobs
    history: History = field(default_factory=lambda: History(Tweaks()))
    prepared: PreparedTrack | None = None     # plan, make-up and gain for live playback


class StaleSettings(Exception):
    """The style, target or reference changed while a background refresh ran: its result is for old settings."""


class AppController:
    def __init__(self) -> None:
        self.items: list[TrackItem] = []
        self.settings = MasterSettings()
        self.reference: Audio | None = None
        self.reference_name: str | None = None
        self.export_failures: list[str] = []
        self._cancel = False
        self._settings_generation = 0             # bumps only for style, target or reference changes
        self._generation = 0                      # bumps whenever settings change and results go stale
        self.spill_dir = Path(tempfile.mkdtemp(prefix="audora-"))

    # -- loading ---------------------------------------------------------------------------
    def add_files(self, paths: Sequence[Path],
                  progress: Callable[[int, int], None] | None = None) -> None:
        for done, path in enumerate(paths, start=1):
            item = TrackItem(Path(path))
            try:
                item.analysis = analyze(load_audio(item.path))
            except Exception as exc:
                item.error = str(exc) or type(exc).__name__
            self.items.append(item)
            if progress:
                progress(done, len(paths))

    # -- settings --------------------------------------------------------------------------
    def set_style(self, name: str) -> None:
        if name not in STYLES:
            raise ValueError(f"Unknown style {name!r}; choose one of {sorted(STYLES)}")
        self.settings = dataclasses.replace(self.settings, style=name)
        self._discard_results()

    def set_target(self, lufs: float) -> None:
        self.settings = dataclasses.replace(self.settings, target_lufs=float(lufs))
        self._discard_results()

    def set_reference(self, path: Path | None) -> None:
        """Match future masters to this track (None clears it). A bad file leaves the old one in place."""
        if path is None:
            self.reference, self.reference_name = None, None
        else:
            path = Path(path)
            audio = load_audio(path)                      # unreadable files raise with the file name
            try:
                analyze(audio)
            except ValueError as exc:
                raise ValueError(f"Reference {path.name}: {exc}") from exc
            self.reference, self.reference_name = audio, path.name
        self._discard_results()

    def _discard_results(self) -> None:
        """Masters made with old settings are stale; drop them (the originals stay loaded)."""
        self._generation += 1
        self._settings_generation += 1
        for item in self.items:
            self._drop_master(item)
            item.prepared = None                  # the plan depends on the style, target and reference
            if item.analysis is not None:
                item.error = None

    @staticmethod
    def _drop_master(item: TrackItem) -> None:
        if item.mastered_path is not None:
            item.mastered_path.unlink(missing_ok=True)
        item.mastered_path, item.after, item.warnings = None, None, []

    # -- per-track knobs ---------------------------------------------------------------------
    def set_tweaks(self, index: int, tweaks: Tweaks, record: bool = True) -> None:
        """Change one track's knobs: its old master is dropped (other tracks keep theirs) and a mastering
        run in progress is told its in-flight result is stale."""
        item = self.items[index]
        item.tweaks = tweaks.clamped()
        if record:
            item.history.push(item.tweaks)
        self._drop_master(item)
        self._generation += 1

    def begin_gesture(self, index: int) -> None:
        self.items[index].history.begin_gesture()

    def end_gesture(self, index: int) -> None:
        self.items[index].history.end_gesture()

    def undo(self, index: int) -> Tweaks:
        item = self.items[index]
        self.set_tweaks(index, item.history.undo(), record=False)
        return item.tweaks

    def redo(self, index: int) -> Tweaks:
        item = self.items[index]
        self.set_tweaks(index, item.history.redo(), record=False)
        return item.tweaks

    def reset_tweaks(self, index: int) -> Tweaks:
        self.set_tweaks(index, Tweaks())
        return self.items[index].tweaks

    # -- live playback preparation ---------------------------------------------------------------
    def prepare(self, index: int, progress=None, cancel=None) -> PreparedTrack:
        """Plan, make-up and gain for playing this track with its own knobs (cached)."""
        item = self.items[index]
        if item.prepared is not None and item.prepared.plan.settings != self.settings:
            item.prepared = None                  # planned for other settings than the ones now chosen
        if item.prepared is not None and item.prepared.tweaks == item.tweaks:
            return item.prepared
        audio = load_audio(item.path)
        if item.prepared is not None:
            item.prepared = refresh_prepared(audio, item.prepared, item.tweaks, cancel=cancel)
        else:
            item.prepared = prepare_track(audio, self.settings, item.tweaks, self.reference, progress, cancel)
        return item.prepared

    def refresh(self, index: int, tweaks: Tweaks, seconds: float = 60.0, cancel=None) -> PreparedTrack:
        """Quickly update the prepared track for knob settings that just changed."""
        item = self.items[index]
        generation = self._settings_generation
        base = item.prepared or self.prepare(index, cancel=cancel)
        new = refresh_prepared(load_audio(item.path), base, tweaks, seconds, cancel=cancel)
        if generation != self._settings_generation:
            raise StaleSettings()        # a style, target or reference change meanwhile: never store this plan
        if seconds >= EXCERPT_SECONDS:
            item.prepared = new          # only the full-length refresh becomes the new baseline; a quick
        return new                       # estimate must not, or the exact one would have nothing to correct

    # -- mastering -------------------------------------------------------------------------
    def cancel(self) -> None:
        """Ask a running master_all to stop after the track it is on."""
        self._cancel = True

    def master_all(self, progress: Callable[[int, int], None] | None = None) -> None:
        self._cancel = False
        generation, settings, reference = self._generation, self.settings, self.reference
        todo = [i for i in self.items if i.analysis is not None and i.mastered_path is None]
        for done, item in enumerate(todo, start=1):
            if self._cancel:
                break
            try:
                result = master(load_audio(item.path), settings, reference, tweaks=item.tweaks)
                if self._generation != generation:       # settings changed meanwhile: this master is stale
                    break
                spill = self.spill_dir / f"{uuid.uuid4().hex}.wav"
                save_wav(result.audio, spill, subtype="FLOAT")
                item.mastered_path, item.after = spill, result.after
                item.warnings, item.error = list(result.warnings), None
            except Exception as exc:
                item.error = str(exc) or type(exc).__name__
            if progress:
                progress(done, len(todo))

    # -- output ----------------------------------------------------------------------------
    def _tag_for(self, item: TrackItem) -> str:
        """The settings part of an exported file name, e.g. "_Balanced_-14LUFS" or "..._custom"."""
        if item.tweaks.loudness_lufs is not None:
            target = item.tweaks.loudness_lufs
        elif self.reference is not None:
            target = integrated_lufs(self.reference)
        else:
            target = self.settings.target_lufs
        return settings_tag(self.settings.style, target, item.tweaks)

    def export(self, index: int | None, out_dir: Path | None, fmt: str) -> list[Path]:
        """Write masters to out_dir (None = next to each source). index None = every mastered track."""
        fmt = fmt.lower().lstrip(".")
        if fmt not in _FORMATS:
            raise ValueError(f"Unknown export format {fmt!r}; choose one of {list(_FORMATS)}")
        chosen = self.items if index is None else [self.items[index]]
        written: list[Path] = []
        self.export_failures = []
        for item in chosen:
            if item.mastered_path is None:
                if index is not None:
                    raise ValueError(f"{item.path.name} has not been mastered yet")
                continue
            out = None
            try:
                dest = Path(out_dir) if out_dir is not None else item.path.parent
                dest.mkdir(parents=True, exist_ok=True)
                out = output_path(item.path, dest, fmt, self._tag_for(item))
                (save_wav if fmt == "wav" else save_mp3)(load_audio(item.mastered_path), out)
                written.append(out)
            except Exception as exc:                  # one failing file must not stop the others
                if out is not None:
                    out.unlink(missing_ok=True)       # no half-written file left in the way
                self.export_failures.append(f"{item.path.name}: {exc}")
        return written

    def close(self) -> None:
        shutil.rmtree(self.spill_dir, ignore_errors=True)
