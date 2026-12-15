# AUDORA - Manual Correction Controls and Tone-Neutral Compression - Design

Date: 2026-12-15
Status: **Draft, waiting for approval**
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
3. **Quick hearing of changes:** after a knob is released, a 30 s section of the song re-renders in about a second and plays. The whole song is rendered on export.
4. **Compare fairly:** Gain Match (original and master at equal loudness; already built), Bypass (the untouched original), Undo, Redo, Reset. Settings are kept per track.
5. **See what changed:** a spectrum display of original against master, and numeric readouts of loudness and peak.
6. **Exports named with their settings**, like the owner's files, for example `Name_audora_Balanced_-14LUFS.wav`.

## 3. Non-goals

- Controls that act live while the song plays (see section 5, approach B).
- A real DAW plugin, new automatic-mastering intelligence, saved presets, or settings that persist after the app closes.
- Changes at different points of the song (automation).

## 4. Anti-goals (failure even if it works)

- With every knob at its default, the output must match today's automatic master, apart from the tone-neutral compression fix. No knob may change anything on its own.
- A boost must not sneak in as extra loudness: the master is always brought back to the chosen loudness target and the -1 dBTP ceiling holds at every knob setting, including everything at maximum.
- A preview that sounds different from what is exported.

## 5. Approaches

| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | **Quick preview.** Render a 30 s section after each knob release; render the full song at export. | Reuses the tested engine. Changes are heard about a second after release, not while dragging. |
| B | Truly live: process audio in a continuous stream. | Knobs work during playback, but needs a rebuild of every stage. The long road to a real plugin. |
| C | Re-render the whole song on every change. | About 20 s per change for a 4-minute song. Too slow. |

The owner did not choose between A and B and described only what they want to be able to do, so A is my call. Moving to B later does not discard the controls: only the renderer changes.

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

**Preview.** The whole-song analysis and per-band levels are computed once per track and cached. A preview processes the chosen section (with 2 s of lead-in so filters settle) using those cached values. Its loudness gain is the full track's gain adjusted by how much the section's loudness changed, so previews at different knob positions are comparable. Export recomputes everything exactly from the whole track.

**Window.** The existing window grows a control panel laid out like LANDR's: style tabs on top, the spectrum display, three groups of knobs (EQ and Presence; De-esser and Stereo; Dynamics), the Loudness knob with LUFS and peak meters, Gain Match, Bypass, Undo, Redo and Reset. Dragging a knob that is part of one gesture counts as a single undo step.

**Exports.** `<name>_audora_<Style>_<target>LUFS.wav`; a track with changed knobs gets `_custom` appended. Existing collision numbering (`_2`, `_3`) stays.

## 7. Constraints

Python and PySide6 as built; the Windows build in GitHub Actions must stay green; no network use at run time; the original files are never changed.

## 8. Verification

- Compression: on a signal with strong top-band peaks, no band's level shifts by more than 0.5 dB through the compressor; run on the owner's song locally (not committed) to confirm the band changes above shrink.
- Defaults: a master with default `Tweaks` equals a master without them, sample for sample.
- Each knob moves the measured result the right way by about the right amount (for example Low +6 dB raises the 60 and 150 Hz bands by 5 to 7 dB; Stereo +100 % raises side/mid; De-esser Frequency picks the band that is cut).
- Safety: with every knob at both extremes, the output is finite, within the -1 dBTP ceiling and within 0.3 LU of the target.
- Preview against export: for the same section the two agree within 0.5 LU and 1 dB per band.
- Undo and redo restore exact knob values, and several quick edits in one drag are one step.

## 9. Milestones

1. Tone-neutral compression, with its test.
2. `Tweaks` and their effect in the chain, with tests for every knob.
3. The preview renderer, with the preview-against-export test.
4. The control panel: knobs, spectrum, meters, Bypass, Undo, Redo, Reset, per-track settings.
5. Export names, README, and a green Windows build.

## 10. Calls I made (owner can override)

- Approach A (quick preview).
- Filter frequencies, Q values and knob ranges in the table in section 6; they are starting values to tune by ear.
- Loudness is a per-track override of the global loudness choice; style stays global.
- The spectrum display is one smoothed curve per version, redrawn after each render.
