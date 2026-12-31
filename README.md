# AUDORA

Local mastering for Suno tracks. Drop in a finished song, choose a style and a loudness, listen to a
fair before/after, and export a mastered file. Everything runs on your own computer: nothing is uploaded.

Your original files are never changed. Masters are saved next to the original (or wherever you choose),
named after what you chose, e.g. `<name>_audora_Balanced_-14LUFS.wav`. If you also moved any of the
tone knobs, `_custom` is added (`<name>_audora_Balanced_-14LUFS_custom.wav`).

## Get the Windows app

1. Open this project on GitHub, then **Actions** and the latest **Build AUDORA for Windows** run.
2. Under **Artifacts**, download **AUDORA-windows** and unzip it.
3. Double-click `AUDORA.exe`.

Windows may show a "protected your PC" warning because the app is not code-signed. Choose
**More info**, then **Run anyway**.

## Using it

1. **Drop your tracks** into the window (WAV, MP3 or FLAC), or use **Add files…**. A folder works too.
2. Pick a **style** (the highlighted button) and a **loudness**, or pick a saved **preset**.
3. Press **▶ Play**.
4. **Move any knob while the song plays**: you hear the change at once. To turn a knob, drag straight up
   or down, or point at it and **scroll the mouse wheel** (hold **Shift** for fine steps; double-click
   resets it). **Bypass** switches to your
   original, and **Gain Match** keeps the two at the same loudness so the louder one cannot fool you.
5. When it sounds right, press **Master** (bottom left).
6. **Export WAV** (24-bit) or **Export MP3**, and choose the folder. The export uses exactly the
   knob settings you hear.

### The control panel

| Control | What it does |
|---|---|
| **Equalizer: Low / Mid / High** | ±6 dB shelves and a mid bell (about 120 Hz, 600 Hz, 6 kHz). |
| **Presence** | 0 to +6 dB around 3 kHz: vocals closer and clearer. |
| **De-esser: Amount / Frequency** | Tames "s" sounds and harsh edges; the frequency picks where (4–10 kHz). |
| **Stereo field: Focus ↔ Wide** | −100% (narrower, bass stays centred) to +100% (wider). |
| **Dynamics: Compression** | Less (open) to more (glued) compression. The compressor makes up its own level loss, so moving it does not change the tone. |
| **Dynamics: Character** | How fast and punchy the compressor feels. |
| **Dynamics: Saturation** | Subtle warmth (positive) to cleaner (negative). |
| **Loudness** | −30 to −5 LUFS, with live loudness and true-peak meters. |
| **↶ ↷ Reset** | Undo and redo every knob move; Reset puts all knobs back to neutral. |

Every knob starts at neutral, and the numbers above are **starting values**: tune them by ear.
The spectrum display shows what you are hearing.

**No sound card or speakers?** AUDORA then says "Live playback unavailable…" under the transport. You can
still master and export; only the live listening is off.

Changing the style or the loudness re-prepares the track, so you always export what
the screen describes.

### Styles

| Style | Sound |
|---|---|
| **Warm** | Softer highs, a little more body and saturation. |
| **Balanced** (default) | Neutral. Closest to a natural tonal balance. |
| **Open** | Brighter and more forward, slightly punchier. |

### Loudness

| Choice | Level | Use it for |
|---|---|---|
| **Streaming** (default) | -14 LUFS | Spotify, YouTube, Apple Music and similar |
| **Louder** | -11 LUFS | A bit more energy |
| **Loud** | -9 LUFS | Club-style loudness; may reduce dynamics (you will be told) |
| **Custom** | any value | Anything else |

The peak ceiling is -1 dBTP, and AUDORA never exceeds it.

### Presets

The **Presets** list starts with ready-made settings for Pop, Rock, Hip-hop / Trap, EDM, R&B, Country,
Acoustic and Lo-fi. They are starting points: adjust them by ear. Some of them raise the loudness, and
the -9 LUFS ones (Hip-hop / Trap, EDM) need heavy limiting on quieter songs.

**Save preset…** remembers the style, the loudness and the selected track's knobs under a name, listed
below the genres. Pick a preset from the **Presets** list to apply it to the selected track (the style and loudness apply to every
track). Saving with the same name replaces it. Presets are small files in `%APPDATA%\AUDORA\presets`.

### What AUDORA looks out for in Suno tracks

- harsh or brittle highs, and sibilant vocals (a dynamic cut that only acts when needed)
- a hard high-frequency cutoff left by MP3-style encoding (it will not boost frequencies that are not there)
- tracks that are already loud (it backs off instead of squashing them further)
- left and right channels that cancel in mono (you get a warning)

## For developers

```bash
pip install -e ".[ui,dev]"
python -m pytest -q
```

Command line (no window):

```bash
audora master "my song.wav" --style warm --target louder --format wav
audora master a.wav b.wav --out masters --reference "song i love.wav"   # match a song (command line only)
```

Headless self-check (also run by the Windows build against the packaged app):

```bash
audora --selftest
```

Design and plan: `docs/superpowers/specs/` and `docs/superpowers/plans/`.
