# AUDORA

Local mastering for Suno tracks. Drop in a finished song, choose a style and a loudness, listen to a
fair before/after, and export a mastered file. Everything runs on your own computer: nothing is uploaded.

Your original files are never changed. Masters are saved next to the original (or wherever you choose)
as `<name>_audora.wav`.

## Get the Windows app

1. Open this project on GitHub, then **Actions** and the latest **Build AUDORA for Windows** run.
2. Under **Artifacts**, download **AUDORA-windows** and unzip it.
3. Double-click `AUDORA.exe`.

Windows may show a "protected your PC" warning because the app is not code-signed. Choose
**More info**, then **Run anyway**.

## Using it

1. **Drop your tracks** into the window (WAV, MP3 or FLAC), or use **Add files…**. A folder works too.
2. Pick a **style** and a **loudness**.
3. Press **Master**.
4. Press **Preview A/B** and use **Switch A/B** to hear the original and the master. The two are
   played at the same loudness, so the louder one cannot fool you.
5. **Export WAV** (24-bit) or **Export MP3**, and choose the folder.

Changing the style, the loudness or the reference throws away the old masters, so you always export
what the screen describes.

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

### Reference track

**Reference…** lets you pick a song you love. AUDORA matches its tonal balance and its loudness
(the loudness choice is then ignored). EQ moves are still limited to ±3 dB, so a very different
reference will not wreck your track.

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
audora master a.wav b.wav --out masters --reference "song i love.wav"
```

Headless self-check (also run by the Windows build against the packaged app):

```bash
audora --selftest
```

Design and plan: `docs/superpowers/specs/` and `docs/superpowers/plans/`.
