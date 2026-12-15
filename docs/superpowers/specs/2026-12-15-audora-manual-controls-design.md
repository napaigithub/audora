# AUDORA - Live Manual Controls, Streaming Engine and Tone-Neutral Compression - Design

Date: 2026-12-15
Status: **Approved by the owner, with approach B (truly live knobs)**
Builds on: `2026-12-15-suno-mastering-app-design.md` (the app as shipped in pull request 1).

## 1. Intent and why

The owner tested AUDORA on one real Suno song ("No More Borrowed Names", 4 min 34 s, 48 kHz, MP3) at all three loudness settings and wants the correction controls shown on LANDR's plugin screen (EQ, presence, de-esser, stereo field, dynamics, loudness, gain match, bypass, undo) so they can fix what the automatic master leaves wrong. The final say on the sound should be theirs.

Measuring the original against the three masters showed a real defect in the automatic chain, not only a missing feature:

| Band (Hz) | 60 | 150 | 400 | 1000 | 2500 | 6000 | 12000 |
|---|---|---|---|---|---|---|---|
| Change in the Streaming master vs the original (dB, relative) | +0.9 | +2.6 | +1.9 | -1.3 | 0.0 | -1.8 | -2.3 |

The Balanced style asks for a brighter track than this one, yet the master came out bassier and duller. Stage by stage on a 90 s excerpt, the automatic EQ did its job (+1.3 dB at 6 kHz, +1.0 dB at 12 kHz); the **3-band compressor** then cut the top bands by about 2.1 dB and lifted the low bands by 1.4 to 2.0 dB, because each band is turned down with no make-up gain and the top band loses the most (5.5 dB of level). A prototype that restores each band's level after compression brought every band to within +-0.8 dB of the EQ result and still reduces level swings (loudness range 7.2 to 4.7 LU in the owner's Streaming master).

Other measurements from the owner's files: all three hit their targets (-14.01, -11.03, -9.22 LUFS, -1.00 dBTP, no clipping); the stereo image is narrow (side/mid 0.21); the Loud master loses 4.3 dB of crest factor; the source MP3 has a lossy cutoff near 18.2 kHz.

## 2. Goals

1. **Tone-neutral compression.** The 3-band compressor must not change the tonal balance. Each band's level is restored after compression.
2. **A manual correction panel**, as trims on top of the automatic master (all default to "no change"):
   - EQ Low, Mid, High, each +-6 dB, applied after the automatic EQ and not limited by its +-3 dB cap
   - Presence: 0 to +6 dB around 3 kHz
   - De-esser: Amount (extra cut up to 10 dB) and Frequency (4 to 10 kHz)
   - Stereo Field: Focus (narrower, down to mono) to Wide (up to twice as wide), shown as a percentage
   - Dynamics: Compression (off to double strength), Character (smooth to punchy), Saturation
   - Loudness: -20 to -6 LUFS, with a LUFS and peak meter
3. **Truly live knobs.** The song plays through the engine in a continuous stream, and every knob changes what you hear within about a quarter of a second, with no clicks and no dropouts, including while you drag. Play, pause and seeking work. The same engine renders the exported file, so what you hear is what you export.
4. **Compare fairly:** Gain Match (original and master at equal loudness; already built), Bypass (the untouched original), Undo, Redo, Reset. Settings are kept per track.
5. **See what changed:** a spectrum display of original against master, and numeric readouts of loudness and peak.
6. **Exports named with their settings**, like the owner's files, for example `Name_audora_Balanced_-14LUFS.wav`.

## 3. Non-goals

- A real DAW plugin (this work only prepares the road to one), new automatic-mastering intelligence, saved presets, or settings that persist after the app closes.
- Changes at different points of the song (automation).

## 4. Anti-goals (failure even if it works)

- With every knob at its default, the output must match today's automatic master, apart from the tone-neutral compression fix. No knob may change anything on its own.
- A boost must not sneak in as extra loudness: the master is always brought back to the chosen loudness target and the -1 dBTP ceiling holds at every knob setting, including everything at maximum.
- Live playback that sounds different from the exported file.
- Clicks, zipper noise or dropouts when a knob moves or the window is busy.
- The window or the sound freezing while a file is analysed or exported.

## 5. Approaches

| | Approach | Trade-off |
|---|---|---|
| A | Quick preview: re-render a 30 s section after each knob release. | Reuses the existing engine, but changes are heard only after release and playback differs from export. |
| **B (chosen by the owner)** | **Truly live:** process audio in a continuous stream through one engine for playback and export. | A large rewrite of every stage, but it is the only way knobs work during playback, and it is the road to a real plugin. |
| C | Re-render the whole song on every change. | About 20 s per change for a 4-minute song. Too slow. |

Feasibility was measured before committing to B: the heaviest stages of the chain (8 EQ filters, 3-band split, compressor control, saturation at 2x oversampling, 4x oversampled true-peak detection) take about 0.9 ms per 21 ms block of audio in the development container, roughly 24 times faster than real time. A Python engine therefore has the headroom to run live and to export a 4-minute song in about 10 seconds.

## 6. Design

**Parameters.** A single frozen `Tweaks` value holds the knobs, every field defaulting to neutral. The mastering chain takes it as an extra argument, `master(audio, settings, reference, tweaks)`. Knobs are offsets from the style (0 = the style's own value).

| Knob | Range | Effect |
|---|---|---|
| EQ Low / Mid / High | -6 to +6 dB | low shelf 120 Hz, bell 600 Hz (Q 0.7), high shelf 6 kHz |
| Presence | 0 to +6 dB | bell 3.2 kHz (Q 0.9) |
| De-esser Amount, Frequency | 0 to 10 dB, 4 to 10 kHz | the existing dynamic high-band cut, centred on the chosen frequency, in addition to the automatic one |
| Stereo Field | -100 % to +100 % | width = style width at 0; mono at -100 %; 2.0 at +100 % |
| Compression | -100 % to +100 % | compressor ratio excess scaled from 0 (off) to 2 times the style's |
| Character | smooth -1 to punchy +1 | attack times multiplied by 2 to the power x, release times by 2 to the power -x |
| Saturation | -1 to +1 | style saturation plus x times 0.5, kept between 0 and 1 |
| Loudness | -20 to -6 LUFS | the per-track loudness target |

**Streaming engine.** Every stage becomes a processor that keeps its own state and handles audio in blocks (default 1024 frames). One `StreamChain` runs them in order; the same chain serves live playback and file export (export just runs it as fast as it can). Rules every stage must follow:
- the output must not depend on how the audio is cut into blocks (same result for 256, 1024 or 4000 frames);
- no stage looks into the future beyond a fixed, declared latency (the limiter's 5 ms look-ahead), and the chain reports its total latency so the player can line the original up with the master;
- a knob change is applied as a short smooth ramp (about 30 ms), never a jump;
- the zero-phase de-harsh filter and 1 s centred averages are replaced by causal designs (a 3-way split-and-sum band, a running average of the past second), because a stream cannot look ahead.

**Whole-track plan.** When a track is added, a one-off analysis pass computes what today's chain computes (tonal balance, harshness, per-band levels, loudness) and turns it into the plan the stream uses (automatic EQ, compressor thresholds, de-harsh amount). A calibration pass then runs the stream once, silently, to learn each compressor band's average level change (restored by constant make-up gain, which makes compression tone-neutral) and the loudness gain that lands on the target.

**Staying on loudness while knobs move.** The live gain uses the last calibration plus a quick estimate of how the moved knob changes loudness (from the track's average spectrum). When the knobs have been still for about half a second, a background calibration runs and the gain glides to the exact value. Within 3 seconds of the last change, loudness is within 0.3 LU of the target. Export always calibrates first, so it is exact.

**Playback.** A render thread keeps about 200 ms of finished audio ahead in a ring buffer; the sound-card callback only copies from it, so a busy window cannot cause dropouts. Transport: play, pause, seek. Bypass crossfades (20 ms) to the original; Gain Match plays the original scaled to the master's loudness. If there is no usable audio output, the app still opens and exports, and says plainly that live playback is unavailable. Meters (LUFS, peak) and the spectrum are read from the engine's output about 10 to 20 times a second.

**Window.** The existing window grows a control panel laid out like LANDR's: style tabs on top, the spectrum display, three groups of knobs (EQ and Presence; De-esser and Stereo; Dynamics), the Loudness knob with LUFS and peak meters, Gain Match, Bypass, Undo, Redo and Reset. Dragging a knob that is part of one gesture counts as a single undo step. Analysis, calibration and export run on background threads with a progress bar.

**Engine layout (road to a plugin).** The streaming processors live in their own package with no dependency on files, Qt or the sound card, so the same code can later sit inside a plugin shell. Analysis, planning, the player and the window are separate layers around it. Once the stream matches the old offline chain in tests, batch, command line and export all switch to it and the old offline stage code is deleted, so there is one implementation, not two.

**Exports.** `<name>_audora_<Style>_<target>LUFS.wav`; a track with changed knobs gets `_custom` appended. Existing collision numbering (`_2`, `_3`) stays.

## 7. Constraints

Python and PySide6 as built; the Windows build in GitHub Actions must stay green; no network use at run time; the original files are never changed.

## 8. Verification

- Compression: on a signal with strong top-band peaks, no band's level shifts by more than 0.5 dB through the compressor; run on the owner's song locally (not committed) to confirm the band changes above shrink.
- Defaults: a master with default `Tweaks` equals a master without them, sample for sample.
- Each knob moves the measured result the right way by about the right amount (for example Low +6 dB raises the 60 and 150 Hz bands by 5 to 7 dB; Stereo +100 % raises side/mid; De-esser Frequency picks the band that is cut).
- Safety: with every knob at both extremes, the output is finite, within the -1 dBTP ceiling and within 0.3 LU of the target.
- Block independence: the same song through the stream in blocks of 256, 1024 and 4000 frames gives the same output (within 1e-5).
- Agreement with the existing offline chain (until it is retired): with default knobs, loudness within 0.3 LU and every band within 1 dB, apart from the compression tone fix.
- Speed: the whole chain processes at least 10 times faster than real time on the development container; export of a 4-minute song takes under 30 s.
- No clicks: a step change of any knob during a steady tone produces no sample-to-sample jump above a small threshold.
- No dropouts: with the render thread competing with a busy window thread, the player never runs dry (tested against a fake sound card).
- Loudness settling: after a knob move, loudness is within 0.3 LU of target within 3 s.
- Playback and export: the file exported with the knobs where they were left matches what the stream produced for the same knobs.
- Undo and redo restore exact knob values, and several quick edits in one drag are one step.

## 9. Milestones

1. **Streaming core:** stateful processors for filters and EQ, the crossover, compressor (with tone-neutral make-up), de-harsh, saturation, stereo and limiter, the block runner with smooth parameter changes, and the equivalence, block-independence and speed tests.
2. **Whole-track plan and calibration:** analysis into a plan, the calibration pass, loudness gain, and the settling behaviour.
3. **Knobs:** the `Tweaks` model and its effect in the stream, with a test for every knob and the extreme-setting safety test.
4. **Player:** render thread, ring buffer, sound-card output (and a fake one for tests), transport, Bypass and Gain Match crossfades, meters.
5. **Control panel:** knobs, spectrum, meters, Undo, Redo, Reset, per-track settings, background jobs.
6. **Switch over and finish:** export, batch and command line move to the stream, the old offline stages are removed, export names, README, and a green Windows build.

## 10. Calls I made (owner can override)

- Approach B was the owner's choice. How it is built is my call: Python and numpy as now, `sounddevice` (PortAudio) for the sound card, 1024-frame blocks, a 200 ms render-ahead buffer, a 30 ms knob ramp.
- If the computer has no usable audio output, the app still works for export and says so.
- The old offline engine is removed at the end, not kept alongside (one implementation).
- Filter frequencies, Q values and knob ranges in the table in section 6; they are starting values to tune by ear.
- Loudness is a per-track override of the global loudness choice; style stays global.
- The spectrum display is one smoothed curve per version, redrawn after each render.
