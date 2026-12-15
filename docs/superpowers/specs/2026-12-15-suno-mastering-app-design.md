# AUDORA — Design

Date: 2026-12-15
Status: **Approved by the owner (2026-12-15)**. The app is named AUDORA.

## 1. Intent and why

The owner makes songs with Suno AI and publishes them straight from Suno, with no DAW and no mixing step. They want a one-person tool that takes a finished Suno track and returns a better-sounding, properly loud master, similar in spirit to LANDR's mastering. It is for their own use.

The LANDR Mastering Plugin was the inspiration. LANDR's plugin is a real-time DAW plugin (VST3/AU/AAX) with Warm / Balanced / Open styles, a Loudness control with LUFS and true-peak metering, EQ, compression, saturation, stereo width, de-essing and gain-matched A/B. Because this owner has no DAW and works with whole files, the right shape is a **standalone Windows app that works on whole files offline**, not a plugin. The plugin is a possible later phase and is deliberately not built now.

This is an original implementation. It does not copy LANDR's code, trained models, name, or branding.

## 2. Goals

1. Drop a Suno WAV or MP3 into a window, pick a style and loudness target, and get a mastered file in under a minute for a typical 3–4 minute song.
2. The master sounds better than the input at **matched loudness**. Louder alone does not count as better.
3. Handle Suno's typical weaknesses: harsh or brittle highs, sibilant vocals, lossy-codec cutoffs, tracks that are already loud, and a shaky stereo image.
4. Hit the chosen loudness target accurately and never exceed the true-peak ceiling.
5. Batch mode: drop many tracks, get many masters.
6. Runs on Windows as a single `.exe` with no install steps beyond unzip and run.

## 3. Non-goals (v1)

- No DAW plugin (VST3/AU/AAX).
- No machine-learning or genre-detecting model. Styles are rule-based.
- No stem mastering, no mixing, no editing or trimming.
- No cloud service, accounts, or uploads. Everything runs locally.
- No Mac or Linux installers. The engine itself is cross-platform, but only Windows is packaged.

## 4. Anti-goals (failure even if it "works")

- Over-processing: a master that is louder but squashed, harsh, or distorted.
- Any clipping or inter-sample overs above the ceiling.
- A "mastered" file that sounds different mainly because it changed level, which would make the comparison unfair.
- A tool that needs audio-engineering knowledge to get a good result. The defaults must be good.

## 5. Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | Rule-based auto-master: measure the track, set EQ / compression / saturation / limiter by rule | Fast to build, testable, fully ours. Less adaptive than a trained model. |
| **B (chosen)** | A, plus optional **reference-track matching** (match tonal balance and loudness to a track the user likes) | Most of the "smart" feel with no training data. Quality depends on the reference. |
| C | A plus a trained model that predicts settings | Closest to LANDR. Needs a large dataset of mix/master pairs. Not realistic for v1. |

Delivery format was also considered: DAW plugin, web app, standalone app. Standalone was chosen because the owner has no DAW and publishes whole files straight from Suno. The engine stays separate from the app so a plugin can be added later (see §9).

## 6. Design

### 6.1 Flow

```
Drop file(s) → Analyze → Plan (style + target) → Process → Preview A/B → Export
```

### 6.2 Analysis (measure before touching anything)

- Integrated and short-term loudness (LUFS, ITU-R BS.1770) and true peak.
- Dynamics: crest factor and loudness range, to detect already-limited material.
- Spectrum versus a target tonal curve per style.
- **Bandwidth detection:** find a hard high-frequency cutoff from MP3-style encoding (often near 16 kHz) so the app does not boost frequencies that are not there.
- Stereo: width, mid/side balance, mono-compatibility (phase correlation).
- Sibilance and harshness energy in the 5–16 kHz region.

### 6.3 Processing chain (in order)

1. Gentle high-pass near 25 Hz and DC removal.
2. EQ: nudges toward the style's target curve, limited to about ±3 dB so it cannot wreck the track.
3. Dynamic de-harsh and de-ess in the 5–14 kHz area, only acting when the measurement says it is needed.
4. 3-band compressor with settings scaled to how dynamic the track already is.
5. Saturation, light, by style.
6. Stereo width via mid/side, with bass kept mono below roughly 120 Hz.
7. Gain to the loudness target, then a true-peak limiter at the ceiling (default -1 dBTP), using oversampling.

If analysis shows the track is already loud and compressed, stages 4 and 7 back off instead of pushing harder.

### 6.4 Styles

- **Warm:** softer highs, a bit more saturation and low-mid body.
- **Balanced (default):** closest to the target curve with neutral character.
- **Open:** brighter and more forward, slightly punchier compression.

### 6.5 Loudness targets

Streaming (-14 LUFS, default), Louder (-11 LUFS), Loud (-9 LUFS), plus a custom value. Ceiling is -1 dBTP. A warning appears if the requested target would require crushing the dynamics.

### 6.6 Reference matching (last milestone)

The user drops a reference track. The app matches its overall tonal balance and loudness, still bounded by the same ±3 dB EQ limit and the same ceiling.

### 6.7 What the user sees

```
┌───────────────────────────────────────────────┐
│  Drop your Suno tracks here                   │
├───────────────────────────────────────────────┤
│  song.wav   -9.8 LUFS  -0.2 dBTP   [Analyzed] │
│  Style:  ( Warm )  (•Balanced)  ( Open )      │
│  Loudness: [ -14 LUFS ▾ ]   Reference: [none] │
│  [ Preview A/B (loudness matched) ]           │
│  Before: -9.8 LUFS   After: -14.0 LUFS        │
│  [ Export WAV 24-bit ]  [ Export MP3 ]        │
└───────────────────────────────────────────────┘
```

Preview A/B plays the original and the master at **matched loudness** so the comparison is fair.

### 6.8 Input and output

Input: WAV and MP3 (and FLAC if cheap to add). Output: 24-bit WAV at the source sample rate; optional MP3 export. Original files are never modified.

## 7. Technology (my calls, not discussed with the owner)

- **Language:** Python 3.11+. Reason: fastest to build and test in this environment, and offline file processing does not need C++.
- **Audio math:** numpy / scipy. Own implementations of the EQ filters, multiband split, compressor and true-peak limiter, so every stage can be tested against known signals.
- **File I/O:** `soundfile` (libsndfile) for WAV/FLAC and MP3 where supported, with a fallback to `ffmpeg` if MP3 read/write is not available in the installed version.
- **Desktop UI:** PySide6 (Qt), because it packages cleanly on Windows. Waveform and A/B playback through Qt multimedia or `sounddevice` (builder's choice).
- **Packaging:** PyInstaller, built on a Windows runner in GitHub Actions. The owner downloads the `.exe` from the build.

## 8. Quality and verification

Automated tests (run here on Linux):

- Loudness lands within ±0.3 LU of the chosen target on a range of test signals.
- True peak never exceeds the ceiling, including inter-sample peaks.
- Level and phase checks: a bypass setting returns the input unchanged; stereo mono-compatibility is not degraded.
- Bandwidth detection correctly flags a 16 kHz lowpassed test file and leaves a full-bandwidth file alone.
- Already-loud input is not pushed harder than it started.
- Batch mode produces one output per input and survives a bad file without stopping.

Listening checks (done by the owner on their own Suno tracks):

- Blind A/B at matched loudness on 5 real tracks: the master should be preferred in most.
- Optional: compare against LANDR's own result on the same track, to see how close it is.

The owner will do the first real listening on Windows. I cannot run the Windows app here.

## 9. Later phases (not in v1)

- A VST3 plugin wrapper reusing the same engine, once the owner starts using a DAW.
- Per-track "assistant" suggestions or a trained model, if reference matching leaves a gap.

## 10. Milestones

1. **Engine and command line:** analysis plus full processing chain, exercised through tests and a CLI.
2. **Desktop app:** drop zone, style and loudness pickers, A/B preview, export, batch mode.
3. **Reference matching.**
4. **Windows packaging:** automated Windows build producing the `.exe`.

## 11. Calls I made for the builder (owner can override)

- Default style Balanced; default target -14 LUFS; ceiling -1 dBTP.
- EQ moves capped at about ±3 dB; bass mono below about 120 Hz.
- Own DSP code instead of an existing mastering library.
- PySide6 for the UI; PyInstaller for the `.exe`.
- MP3 export included but treated as secondary to WAV.

## 12. Still needed from the owner

- A GitHub repository to hold the code and run the Windows builds. The owner has none and asked Claude to create it; it should be created **private** by default.
- App name: **AUDORA** (decided).
