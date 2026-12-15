# AUDORA Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build AUDORA, a Windows desktop app that masters whole Suno tracks (WAV/MP3 in, 24-bit WAV or MP3 out) with Warm / Balanced / Open styles, loudness targets, loudness-matched A/B preview, batch mode and optional reference matching.

**Architecture:** A pure-Python mastering engine (`audora`: analysis, DSP blocks, chain) that knows nothing about the UI, driven by a CLI and by a PySide6 window through a Qt-free controller. DSP is our own numpy/scipy code so every stage is testable against known signals. Windows `.exe` is built by PyInstaller on a GitHub Actions Windows runner.

**Tech Stack:** Python 3.11+, numpy, scipy, soundfile (libsndfile), PySide6, pytest, PyInstaller.

**Spec:** `docs/superpowers/specs/2026-12-15-suno-mastering-app-design.md`

## Global Constraints

- App name **AUDORA**. Package name `audora`, source under `src/audora/`.
- Windows is the only packaged platform; the engine and its tests must also run on Linux (tests run in the Linux dev container).
- Original input files are never modified.
- Export: 24-bit WAV at the source sample rate; optional MP3 (320 kbps).
- Supported sample rates 32000–96000 Hz; anything else raises `ValueError`.
- Defaults: style Balanced, target -14 LUFS, true-peak ceiling -1 dBTP. Targets offered: -14 (Streaming), -11 (Louder), -9 (Loud), plus custom.
- EQ moves capped at ±3 dB (`EQ_LIMIT_DB = 3.0`). Bass is made mono below 120 Hz.
- Loudness must land within ±0.3 LU of target; true peak must never exceed the ceiling (to within 0.01 dB).
- No machine learning, no plugin, no cloud, no network use at run time. Own DSP code (no mastering library).
- Original implementation: no LANDR code, models, names or branding.

## Review Focus

Failure modes the spec implies but does not spell out, most likely first. Each has a test in the task named in brackets.

1. **Mono file** (one channel): processes and exports as mono; no crash in stereo stages. [Task 7, Task 9]
2. **Silent or very short file** (under 1 s, or all digital silence): clear `ValueError`, never NaN or a garbage file. [Task 2, Task 9]
3. **Sample rates other than 44.1/48 kHz** (32 kHz, 96 kHz): filters and band analysis stay valid and the sample rate is preserved. [Task 3, Task 4, Task 9]
4. **Input above full scale** (float samples beyond ±1.0, as MP3 decoders produce): output finite and under the ceiling. [Task 8, Task 9]
5. **Bad or awkward files in a batch** (corrupt file, spaces and non-ASCII in the name, output name colliding with the source): batch continues, original never overwritten. [Task 1, Task 10]

---

### Task 1: Scaffold and audio I/O

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/audora/__init__.py` (`__version__ = "0.1.0"`), `src/audora/audio.py`
- Create: `tests/signals.py` (shared test signals), `tests/test_audio.py`
- `pyproject.toml`: package `audora` from `src/`; dependencies `numpy`, `scipy`, `soundfile`; extras `ui = ["PySide6>=6.6"]`, `dev = ["pytest", "pyinstaller"]`; pytest `pythonpath = ["src", "tests"]`.

**Interfaces:**
- Produces (`audora.audio`):
  ```python
  @dataclass(frozen=True)
  class Audio:
      samples: np.ndarray   # float32, shape (frames, channels), channels 1 or 2
      sr: int
      # properties: channels, frames, duration_s;  replace(samples) -> Audio
  class AudioLoadError(ValueError): ...
  def load_audio(path: str | Path) -> Audio
  def save_wav(audio: Audio, path: str | Path, subtype: str = "PCM_24") -> None
  def save_mp3(audio: Audio, path: str | Path, bitrate_kbps: int = 320) -> None
  def mp3_supported() -> bool
  def output_path(src: Path, out_dir: Path, ext: str) -> Path
  MIN_SAMPLE_RATE = 32000; MAX_SAMPLE_RATE = 96000
  ```
- Produces (`tests/signals.py`):
  ```python
  def sine(freq: float, dur: float, sr: int = 44100, dbfs: float = -20.0, channels: int = 2, phase: float = 0.0) -> Audio
  def pink_noise(dur: float, sr: int = 44100, dbfs: float = -20.0, channels: int = 2, seed: int = 0) -> Audio
  def fake_song(dur: float = 20.0, sr: int = 44100, seed: int = 0) -> Audio   # stereo pink noise with slow amplitude swells plus a few sine "notes"; stands in for music
  def brickwall_lowpass(audio: Audio, cutoff_hz: float) -> Audio             # FFT-domain zeroing above cutoff
  ```

- [ ] **Step 1: Write the failing tests** in `tests/test_audio.py`:
  - `test_wav_round_trip_24bit`: `save_wav` a 1 s stereo sine, `load_audio` it back; `sr` equal, shape equal, `np.max(np.abs(a - b)) < 1e-6`.
  - `test_mono_stays_mono`: mono sine round-trips with shape `(n, 1)`.
  - `test_corrupt_file_raises_audio_load_error`: a text file named `x.wav` raises `AudioLoadError` whose message contains `x.wav`.
  - `test_sample_rate_out_of_range_rejected`: a file at 22050 Hz raises `ValueError`.
  - `test_output_path_never_equals_source`: source `tmp/"my songs"/"ü track.wav"`, `out_dir` the same folder → returns `ü track_audora.wav`; after creating that file, the next call returns `ü track_audora_2.wav`.
  - `test_mp3_round_trip` (`skipif not mp3_supported()`): sr preserved, duration within 0.1 s.
- [ ] **Step 2: Run to verify failure.** Run: `pip install -e ".[dev]" && pytest tests/test_audio.py -v`. Expected: collection errors (`ImportError: audora.audio`).
- [ ] **Step 3: Implement** `audio.py` and `tests/signals.py` per the Interfaces block. `load_audio` reads with `soundfile` as float32 always 2-D, wraps any read error in `AudioLoadError(f"Cannot read {path.name}: ...")`, rejects channel counts above 2 and sample rates outside the range. `mp3_supported()` checks `"MP3" in soundfile.available_formats()`; if false, `save_mp3` shells out to `ffmpeg` on PATH, else raises `RuntimeError`.
- [ ] **Step 4: Run tests.** Run: `pytest tests/test_audio.py -v`. Expected: all pass (MP3 test passes or is skipped).
- [ ] **Step 5: Commit.** `git add pyproject.toml .gitignore src tests && git commit -m "scaffold project and audio I/O"`

### Task 2: Loudness metering

**Files:** Create `src/audora/loudness.py`, `tests/test_loudness.py`

**Interfaces:**
- Consumes: `Audio` (Task 1), `tests/signals.py`.
- Produces:
  ```python
  def integrated_lufs(audio: Audio) -> float      # ITU-R BS.1770-4; -inf if shorter than 400 ms or fully gated
  def loudness_range_lu(audio: Audio) -> float    # 10th–95th percentile of 3 s short-term values, abs gate -70, rel gate -20
  def true_peak_dbtp(audio: Audio) -> float       # 4x oversampled peak in dBTP; -inf for silence
  ```

- [ ] **Step 1: Write failing tests:**
  - `test_stereo_sine_minus20_reads_minus20_lufs`: 997 Hz, -20 dBFS peak both channels, 10 s → `abs(integrated_lufs(x) + 20.0) < 0.1`. Repeat at 48000 and 96000 Hz.
  - `test_mono_sine_reads_3_lu_lower`: same signal mono → `abs(integrated_lufs(x) + 23.01) < 0.1`.
  - `test_silence_and_short_return_minus_inf`: 5 s zeros and a 0.2 s sine both give `float("-inf")`.
  - `test_true_peak_sees_intersample_peak`: 12 kHz sine, `sr=48000`, `phase=pi/4`, 0 dBFS amplitude (sample peaks ≈ 0.707): sample peak is about -3.01 dBFS but `abs(true_peak_dbtp(x) - 0.0) < 0.1`.
  - `test_lra_flat_vs_stepped`: constant-level pink noise → `loudness_range_lu < 1.0`; same noise with the second half 10 dB louder → between 8 and 12.
- [ ] **Step 2: Run to verify failure.** Run: `pytest tests/test_loudness.py -v`. Expected: FAIL (ImportError).
- [ ] **Step 3: Implement** the three functions. K-weighting filter coefficients are derived from the bilinear-transform formulas for the given sample rate (not the fixed 48 kHz table) so 44.1/32/96 kHz are correct. Blocks 400 ms, 75% overlap, channel weight 1.0 each. True peak via `scipy.signal.resample_poly(x, 4, 1, axis=0)`.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `git add src/audora/loudness.py tests/test_loudness.py && git commit -m "add LUFS, LRA and true-peak metering"`

### Task 3: Analysis

**Files:** Create `src/audora/analysis.py`, `tests/test_analysis.py`

**Interfaces:**
- Consumes: `Audio`, `integrated_lufs`, `loudness_range_lu`, `true_peak_dbtp`.
- Produces:
  ```python
  BAND_CENTERS_HZ = (60, 150, 400, 1000, 2500, 6000, 12000)
  @dataclass(frozen=True)
  class Analysis:
      sr: int; loudness_lufs: float; lra_lu: float; true_peak_dbtp: float
      crest_db: float                  # sample peak dBFS minus RMS dBFS (all channels)
      bandwidth_hz: float | None       # None = full bandwidth; else detected lossy cutoff
      band_db: tuple[float, ...]       # one per BAND_CENTERS_HZ, octave-band energy, mean removed
      correlation: float               # L/R correlation, -1..1; 1.0 for mono
      width_ratio: float               # side RMS / mid RMS; 0.0 for mono
      harshness_db: float              # 5–14 kHz energy minus 150–5000 Hz energy, dB
  def analyze(audio: Audio) -> Analysis
  ```

- [ ] **Step 1: Write failing tests:**
  - `test_sine_crest_is_3db`: `abs(analyze(sine(1000, 5)).crest_db - 3.01) < 0.1`.
  - `test_correlation_identical_and_inverted`: identical L/R → `1.0 ± 0.01`; inverted R → `-1.0 ± 0.01`; mono → `1.0`.
  - `test_bandwidth_detects_16k_cutoff`: `brickwall_lowpass(pink_noise(10), 16000)` → `15500 <= bandwidth_hz <= 16500`; unfiltered pink noise → `None`.
  - `test_band_db_mean_removed`: `abs(sum(band_db)/7) < 1e-6`.
  - `test_works_at_32k_and_96k`: `analyze(pink_noise(5, sr=32000))` and `sr=96000` return finite `band_db`.
- [ ] **Step 2: Run to verify failure.** Run: `pytest tests/test_analysis.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement** `analyze`. Band energies from `scipy.signal.welch` (nperseg 8192) of the mono mix, integrated over `[c/√2, c·√2]` clipped to Nyquist. Bandwidth: scan the averaged PSD upward from 10 kHz for a drop of ≥35 dB within 500 Hz relative to the 8–10 kHz level; return that frequency, or `None` if none or if it is ≥ 0.95×Nyquist. Raise `ValueError("Track too short or silent")` when `integrated_lufs` is `-inf`.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `git add src/audora/analysis.py tests/test_analysis.py && git commit -m "add track analysis"`

### Task 4: Filters and EQ

**Files:** Create `src/audora/dsp/__init__.py`, `src/audora/dsp/filters.py`, `src/audora/dsp/eq.py`, `tests/test_eq.py`

**Interfaces:**
- Consumes: `Audio`, `Analysis`, `BAND_CENTERS_HZ`.
- Produces:
  ```python
  # filters.py
  def design_biquad(kind: str, f0: float, sr: int, gain_db: float = 0.0, q: float = 0.707) -> np.ndarray  # SOS shape (1, 6); kind in {"highpass","lowshelf","highshelf","peaking"}; RBJ cookbook
  def apply_sos(audio: Audio, sos: np.ndarray) -> Audio
  # eq.py
  EQ_LIMIT_DB = 3.0
  @dataclass(frozen=True)
  class EqBand: kind: str; f0: float; gain_db: float; q: float
  def apply_bands(audio: Audio, bands: Sequence[EqBand]) -> Audio
  def plan_eq(analysis: Analysis, target_db: tuple[float, ...], strength: float = 0.5) -> list[EqBand]   # 7 bands: lowshelf, 5 peaking (q=1.0), highshelf
  def highpass_dc(audio: Audio, f0: float = 25.0) -> Audio
  ```

- [ ] **Step 1: Write failing tests** (measure with `scipy.signal.sosfreqz`):
  - `test_peaking_gain`: `design_biquad("peaking", 1000, 48000, gain_db=3.0, q=1.0)` has gain `3.0 ± 0.05` dB at 1 kHz.
  - `test_highpass_corner`: `design_biquad("highpass", 25, 44100)` is `-3.0 ± 0.5` dB at 25 Hz and `0 ± 0.1` dB at 1 kHz.
  - `test_plan_eq_never_exceeds_limit`: a very dull analysis (`band_db` far below target at high bands) → every `abs(gain_db) <= 3.0`.
  - `test_plan_eq_flat_when_matching_target`: `band_db == target_db` → every `abs(gain_db) < 0.01`.
  - `test_plan_eq_skips_bands_above_cutoff`: analysis with `bandwidth_hz=10000` → the 12 kHz band has `gain_db == 0.0`; the 6 kHz band can still be non-zero.
  - `test_apply_bands_keeps_shape_and_sr` at 32000 and 96000 Hz.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL (ImportError).
- [ ] **Step 3: Implement.** `plan_eq`: `gain = clip((target - measured) * strength, -3.0, +3.0)` with both curves mean-removed first; a band with `f0 >= 0.9 * bandwidth_hz` gets 0. `apply_bands` runs the biquads with `scipy.signal.sosfilt` in float64 and returns float32.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `git add src/audora/dsp tests/test_eq.py && git commit -m "add biquad filters and EQ planning"`

### Task 5: Dynamics (compressor and 3-band compressor)

**Files:** Create `src/audora/dsp/dynamics.py`, `tests/test_dynamics.py`

**Interfaces:**
- Consumes: `Audio`, `Analysis`, `Style` (Task 9 defines it; this task only reads `style.comp_ratio: float`; tests pass a stand-in object with that attribute).
- Produces:
  ```python
  BACKOFF_CREST_DB = 9.0     # tracks with crest below this are "already limited": ratios forced to 1.0
  @dataclass(frozen=True)
  class BandComp: threshold_db: float; ratio: float; attack_ms: float; release_ms: float; makeup_db: float = 0.0
  def compress(audio: Audio, comp: BandComp) -> Audio                       # feed-forward, stereo-linked detector
  def multiband_compress(audio: Audio, crossovers_hz: tuple[float, float], bands: Sequence[BandComp]) -> Audio   # Linkwitz-Riley 4th order split
  def plan_compression(audio: Audio, analysis: Analysis, style) -> list[BandComp]   # 3 bands
  ```

- [ ] **Step 1: Write failing tests:**
  - `test_static_compression_curve`: 1 kHz sine at -10 dBFS, `threshold_db=-20, ratio=4`, 3 s: settled peak (last second) is `-17.5 ± 0.3` dBFS.
  - `test_below_threshold_untouched`: sine at -30 dBFS, same settings → `max abs diff < 1e-4`.
  - `test_multiband_ratio_one_preserves_level`: pink noise through `multiband_compress` with all ratios 1.0 → RMS within `±0.1 dB` of input.
  - `test_plan_backs_off_when_already_limited`: analysis with `crest_db=6.0` → all three `ratio == 1.0` and `makeup_db == 0.0`; with `crest_db=14.0` → all `ratio > 1.0`.
  - `test_shape_preserved_mono_and_stereo`.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement.** Crossovers 200 Hz and 3000 Hz. `plan_compression`: threshold per band = that band's RMS level in dBFS (from the same split) `+ 3.0`; ratio = `style.comp_ratio`; attack/release (ms) low 30/200, mid 15/150, high 5/100; make-up 0.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `git add src/audora/dsp/dynamics.py tests/test_dynamics.py && git commit -m "add compressor and multiband compressor"`

### Task 6: Dynamic de-harsh / de-ess

**Files:** Create `src/audora/dsp/highs.py`, `tests/test_highs.py`

**Interfaces:**
- Consumes: `Audio`, `Analysis`.
- Produces:
  ```python
  HARSH_FLOOR_DB = -18.0; HARSH_FULL_DB = -10.0     # starting values, tune by ear in Task 13
  def scale_deharsh(analysis: Analysis, max_cut_db: float) -> float          # 0 at/below FLOOR, max_cut_db at/above FULL, linear between
  def tame_highs(audio: Audio, max_cut_db: float, band_hz: tuple[float, float] = (5000.0, 14000.0)) -> Audio
  ```

- [ ] **Step 1: Write failing tests:**
  - `test_cuts_harsh_bursts`: pink noise plus loud 8 kHz bursts, `max_cut_db=4` → energy in 5–14 kHz drops by ≥ 1.5 dB while a 200 Hz tone mixed in changes by `< 0.1 dB`.
  - `test_clean_material_untouched`: pink noise alone → 5–14 kHz energy changes by `< 0.5 dB`.
  - `test_zero_cut_is_identity`: `max_cut_db=0` → `max abs diff < 1e-6`.
  - `test_scale_deharsh_mapping`: `harshness_db=-20` → 0.0; `-10` → `max_cut_db`; `-14` → half.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement** as a dynamic band cut: extract the band with a 4th-order Butterworth bandpass, follow its envelope, compare with a 1 s slow envelope, and when the fast level exceeds the slow one by more than 3 dB reduce the band by the excess (capped at `max_cut_db`, attack 2 ms, release 50 ms) and subtract the removed part from the signal.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `git add src/audora/dsp/highs.py tests/test_highs.py && git commit -m "add dynamic de-harsh stage"`

### Task 7: Saturation and stereo

**Files:** Create `src/audora/dsp/saturation.py`, `src/audora/dsp/stereo.py`, `tests/test_saturation_stereo.py`

**Interfaces:**
- Produces:
  ```python
  def saturate(audio: Audio, amount: float) -> Audio                              # amount 0..1; tanh waveshaper, 2x oversampled, RMS-compensated
  def adjust_stereo(audio: Audio, width: float, mono_below_hz: float = 120.0) -> Audio   # mid/side; mono input returned unchanged
  ```

- [ ] **Step 1: Write failing tests:**
  - `test_saturate_zero_is_identity`: `amount=0` → `max abs diff < 1e-6`.
  - `test_saturate_adds_harmonics_without_level_jump`: 1 kHz sine at -12 dBFS, `amount=0.5` → 3 kHz component above -60 dBc and RMS within `0.5 dB` of input.
  - `test_width_one_no_bass_mono_is_identity`: `width=1.0, mono_below_hz=0` → `max abs diff < 1e-5`.
  - `test_bass_made_mono`: L = 60 Hz sine, R = inverted → side energy below 120 Hz down by ≥ 20 dB.
  - `test_width_scales_side`: pink noise, `width=1.2` → side/mid ratio above 120 Hz rises by `1.58 ± 0.3 dB`.
  - `test_mono_input_unchanged_by_both` (shape `(n,1)`, identical samples).
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement.** `saturate`: `y = tanh(drive*x)/tanh(drive)` with `drive = 1 + 3*amount`, upsample 2x with `resample_poly`, then RMS-match back to input. `adjust_stereo`: M=(L+R)/2, S=(L-R)/2; S scaled by `width`; below `mono_below_hz` S is removed using a 4th-order Linkwitz-Riley low-pass split of S.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `git add src/audora/dsp/saturation.py src/audora/dsp/stereo.py tests/test_saturation_stereo.py && git commit -m "add saturation and stereo width stages"`

### Task 8: True-peak limiter

**Files:** Create `src/audora/dsp/limiter.py`, `tests/test_limiter.py`

**Interfaces:**
- Consumes: `Audio`, `true_peak_dbtp`.
- Produces:
  ```python
  def limit_true_peak(audio: Audio, ceiling_dbtp: float = -1.0, lookahead_ms: float = 5.0, release_ms: float = 80.0) -> tuple[Audio, float]
  # returns (limited audio, maximum gain reduction applied in dB, >= 0). Output has the same length and zero latency.
  ```

- [ ] **Step 1: Write failing tests:**
  - `test_never_exceeds_ceiling_on_loud_noise`: pink noise at +3 dBFS peak (float, above full scale) → `true_peak_dbtp(out) <= -1.0 + 0.01`.
  - `test_intersample_peak_handled`: the 12 kHz / `pi/4` sine boosted by +6 dB (true peak about +6 dBTP) → result `<= -1.0 + 0.01`.
  - `test_below_ceiling_untouched`: peak at -10 dBTP → `max abs diff < 1e-4` and returned reduction `< 0.01`.
  - `test_no_latency_same_length`: output frame count equals input; cross-correlation lag against input is 0.
  - `test_output_finite_for_over_full_scale`: samples reaching ±2.0 → `np.isfinite(out.samples).all()`.
  - `test_reports_gain_reduction`: 6 dB over the ceiling → returned reduction between 5.5 and 8.0.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement.** Detect on a 4x-oversampled copy, compute needed gain per sample, take the minimum over the lookahead window, smooth with a release envelope, apply to the original. Finish with a safety pass: measure `true_peak_dbtp` and, if still above the ceiling, scale the whole signal down by the overshoot.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `git add src/audora/dsp/limiter.py tests/test_limiter.py && git commit -m "add true-peak limiter"`

### Task 9: Styles and mastering chain

**Files:** Create `src/audora/styles.py`, `src/audora/chain.py`, `tests/test_chain.py`

**Interfaces:**
- Consumes: everything from Tasks 1–8.
- Produces:
  ```python
  # styles.py
  @dataclass(frozen=True)
  class Style: name: str; target_db: tuple[float, ...]; eq_strength: float; comp_ratio: float; saturation: float; width: float; max_deharsh_db: float
  STYLES: dict[str, Style]            # "warm", "balanced", "open"
  TARGETS: dict[str, float] = {"streaming": -14.0, "louder": -11.0, "loud": -9.0}
  # chain.py
  @dataclass(frozen=True)
  class MasterSettings: style: str = "balanced"; target_lufs: float = -14.0; ceiling_dbtp: float = -1.0
  @dataclass(frozen=True)
  class MasterResult: audio: Audio; before: Analysis; after: Analysis; warnings: list[str]
  def master(audio: Audio, settings: MasterSettings = MasterSettings(), reference: Audio | None = None) -> MasterResult
  ```
  Style starting values (relative band curves over `BAND_CENTERS_HZ`; tune by ear at the end):

  | style | target_db | eq_strength | comp_ratio | saturation | width | max_deharsh_db |
  |---|---|---|---|---|---|---|
  | warm | (4, 4, 2, 0, -2, -5, -9) | 0.5 | 1.6 | 0.35 | 1.00 | 4.0 |
  | balanced | (3, 3, 1, 0, -1, -3, -6) | 0.5 | 1.8 | 0.25 | 1.05 | 3.5 |
  | open | (2, 2, 0, 0, 0, -2, -4) | 0.5 | 2.0 | 0.15 | 1.10 | 3.0 |

- [ ] **Step 1: Write failing tests** (all on `fake_song` unless stated):
  - `test_hits_target_and_ceiling`: default settings → `abs(after.loudness_lufs + 14.0) <= 0.3` and `after.true_peak_dbtp <= -1.0 + 0.01`. Repeat for targets -11 and -9 (if -9 triggers the warning below, assert the warning is present and the ceiling still holds).
  - `test_already_loud_input_is_attenuated_not_crushed`: input limited to -9 LUFS, crest ~6 dB, target -14 → loudness `-14 ± 0.3`; `after.crest_db >= before.crest_db - 1.0`.
  - `test_already_loud_not_pushed_harder`: same input with target -9 → `after.crest_db >= before.crest_db - 1.0`.
  - `test_warns_when_target_needs_heavy_limiting`: quiet, very dynamic input with target -9 → `warnings` contains a string starting `"Target"` and mentioning `-9`.
  - `test_mono_stays_mono`: mono input → output shape `(n, 1)`, target met.
  - `test_sample_rates_preserved`: inputs at 32000 and 96000 → `result.audio.sr` equal and target met.
  - `test_over_full_scale_input`: `fake_song` scaled ×4 (peaks ≈ +12 dBFS) → finite, ceiling held.
  - `test_silent_or_short_raises`: 5 s zeros and a 0.5 s sine each raise `ValueError`; messages contain `"too short or silent"`.
  - `test_unknown_style_raises`.
  - `test_warns_on_poor_mono_compatibility`: stereo input whose right channel is partly inverted (`before.correlation < 0.0`) → `warnings` contains a string starting `"Mono"`; a normal `fake_song` produces no such warning.
  - `test_original_not_mutated`: input samples identical before and after (`np.array_equal`).
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement** `master` in this order: reject `< 1.0 s` or silent; `before = analyze`; `highpass_dc` → `apply_bands(plan_eq(...))` → `multiband_compress(plan_compression(...))` → `tame_highs(max_cut_db=scale_deharsh(before, style.max_deharsh_db))` → `saturate(style.saturation)` → `adjust_stereo(style.width)` → gain to target → `limit_true_peak`. Loudness loop: measure, apply `target - measured` dB of gain before the limiter, limit, re-measure; at most 3 passes until within 0.3 LU. If the limiter's reported reduction exceeds 6.0 dB, or the target is still missed after 3 passes, append `"Target {x} LUFS needs heavy limiting; dynamics will be reduced"` (or the "not reachable" variant). If `before.correlation < 0.0`, append `"Mono playback may sound thin: left and right are partly out of phase"`. Compute `after = analyze(out)`.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `git add src/audora/styles.py src/audora/chain.py tests/test_chain.py && git commit -m "add styles and mastering chain"`

### Task 10: Batch processing and command line

**Files:** Create `src/audora/batch.py`, `src/audora/cli.py`, `src/audora/__main__.py`, `tests/test_batch.py`

**Interfaces:**
- Consumes: `load_audio`, `save_wav`, `save_mp3`, `output_path`, `master`.
- Produces:
  ```python
  @dataclass
  class BatchItem: source: Path; output: Path | None; result: MasterResult | None; error: str | None
  def process_batch(paths: Sequence[Path], out_dir: Path, settings: MasterSettings, fmt: str = "wav", reference: Audio | None = None, progress: Callable[[int, int], None] | None = None) -> list[BatchItem]
  def main(argv: Sequence[str] | None = None) -> int     # audora master FILE... --style --target --out DIR --format wav|mp3 [--reference FILE]; returns 0 if every file succeeded
  ```
  `__main__.py`: with no arguments starts the GUI (Task 11), `master ...` runs the CLI, `--selftest` runs Task 13's check.

- [ ] **Step 1: Write failing tests:**
  - `test_batch_one_output_per_input`: three generated WAVs → three outputs named `<stem>_audora.wav`, all loadable at the source sample rate.
  - `test_bad_file_does_not_stop_batch`: middle file is garbage → items 1 and 3 succeed, item 2 has `error` set and `output is None`.
  - `test_unicode_and_spaces_in_name`: `"mi canción ñ.wav"` works.
  - `test_never_overwrites_source_or_prior_output`: `out_dir` equals the source folder; source bytes unchanged; running twice produces `_audora.wav` then `_audora_2.wav`.
  - `test_progress_called_per_file`: callback receives `(1,3)`, `(2,3)`, `(3,3)`.
  - `test_cli_returns_nonzero_on_failure`: `main(["master", bad_file, "--out", d])` → non-zero; prints the file name and reason.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement** both modules. Catch `Exception` per file inside `process_batch`, store `str(exc)`. Export WAV as 24-bit.
- [ ] **Step 4: Run tests.** Expected: PASS. Then run the CLI by hand on one `fake_song` WAV and confirm a file appears.
- [ ] **Step 5: Commit.** `git add src/audora/batch.py src/audora/cli.py src/audora/__main__.py tests/test_batch.py && git commit -m "add batch processing and CLI"`

### Task 11: Preview and desktop app

**Files:** Create `src/audora/preview.py`, `src/audora/ui/__init__.py`, `src/audora/ui/controller.py`, `src/audora/ui/main_window.py`, `src/audora/app.py`, `tests/test_preview.py`, `tests/test_controller.py`

**Interfaces:**
- Consumes: `master`, `process_batch` pieces, `Analysis`.
- Produces:
  ```python
  # preview.py
  def loudness_matched_pair(original: Audio, mastered: Audio) -> tuple[Audio, Audio]   # attenuates the louder one down to the quieter one's integrated LUFS; never boosts
  # ui/controller.py (no Qt imports)
  @dataclass
  class TrackItem: path: Path; audio: Audio | None; analysis: Analysis | None; result: MasterResult | None; error: str | None
  class AppController:
      items: list[TrackItem]; settings: MasterSettings; reference: Audio | None
      def add_files(self, paths: Sequence[Path]) -> None          # loads and analyzes; failures stored in TrackItem.error
      def set_style(self, name: str) -> None
      def set_target(self, lufs: float) -> None
      def master_all(self, progress: Callable[[int, int], None] | None = None) -> None
      def export(self, index: int | None, out_dir: Path, fmt: str) -> list[Path]   # index None = every mastered track
  # app.py
  def main() -> int          # starts QApplication and MainWindow
  ```
  Window layout (as in the spec's sketch): drop zone; track list with before LUFS / dBTP; style radio buttons (Warm, Balanced default, Open); loudness drop-down (-14, -11, -9, custom); reference file button (greyed until Task 12); **Preview A/B** toggle playing the loudness-matched pair; before/after readout; Export WAV and Export MP3 buttons. Mastering runs on a `QThread` worker so the window stays responsive; per-track warnings shown beneath the list.

- [ ] **Step 1: Write failing tests:**
  - `test_loudness_matched_pair`: original -9 LUFS, master -14 → both return `-14 ± 0.1` LUFS and the original's samples were attenuated, the master's unchanged.
  - `test_pair_never_boosts`: original quieter than master → master attenuated, original unchanged.
  - `test_controller_adds_good_and_bad_files`: one WAV and one garbage file → two items, second has `error`, first has `analysis`.
  - `test_controller_master_and_export`: after `master_all`, `export(None, out_dir, "wav")` writes one `_audora.wav` per good item and none for the failed one.
  - `test_main_window_builds_offscreen` (`QT_QPA_PLATFORM=offscreen`, skipped if PySide6 missing): constructing `MainWindow(AppController())` succeeds and its style buttons include `"Balanced"` checked by default.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement** the four modules. Playback: write the two pair members to temp WAVs and use `QMediaPlayer` (builder's choice if `QAudioSink` is simpler); A/B toggle swaps source at the same position. Never write into the source folder without the user choosing it; default export folder is next to the source.
- [ ] **Step 4: Run tests.** Run: `QT_QPA_PLATFORM=offscreen pytest tests/test_preview.py tests/test_controller.py -v`. Expected: PASS. Launch the app offscreen for 2 seconds as a smoke check.
- [ ] **Step 5: Commit.** `git add src/audora tests && git commit -m "add A/B preview and desktop app"`

### Task 12: Reference matching

**Files:** Modify `src/audora/chain.py`, `src/audora/cli.py`, `src/audora/ui/controller.py`, `src/audora/ui/main_window.py`; Create `tests/test_reference.py`

**Interfaces:**
- Consumes: `master(..., reference=...)` parameter already in the Task 9 signature (until now it is ignored).
- Produces: when `reference` is given, `master` uses the reference's mean-removed `band_db` as `target_db` (still through `plan_eq`, so still capped at ±3 dB) and sets the loudness target to the reference's integrated LUFS, clamped to the ceiling; a `warnings` entry says the reference loudness was used. `AppController.set_reference(path: Path | None) -> None`; CLI `--reference FILE`.

- [ ] **Step 1: Write failing tests:**
  - `test_reference_pulls_tone_toward_reference`: input dull, reference bright (`pink_noise` with a +6 dB high shelf) → after-mastering 12 kHz `band_db` is higher than with no reference.
  - `test_reference_eq_still_capped`: with an extreme reference every EQ band gain is `<= 3.0` (inspect via `plan_eq`).
  - `test_reference_sets_loudness`: reference at -11 LUFS → result within `0.3` of -11 and ceiling held.
  - `test_no_reference_unchanged_behaviour`: Task 9 results identical when `reference=None`.
  - `test_controller_set_reference_none_clears_it`.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement** in `chain.py`, wire the CLI flag and the window's reference button and a "clear" action.
- [ ] **Step 4: Run tests.** Expected: PASS, including all earlier tests (`pytest -q`).
- [ ] **Step 5: Commit.** `git add -A src tests && git commit -m "add reference matching"`

### Task 13: Windows packaging and CI

**Files:** Create `.github/workflows/build-windows.yml`, `packaging/run_audora.py`, `README.md`; Modify `src/audora/__main__.py`

**Interfaces:**
- Produces: `python -m audora --selftest` masters a built-in synthetic signal headlessly (no window) and exits 0 only if the result meets the target and ceiling; used in CI against the built `.exe`.

- [ ] **Step 1: Write the failing test** `tests/test_selftest.py::test_selftest_exits_zero`: `main(["--selftest"]) == 0`.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement** `--selftest`; `packaging/run_audora.py` (`from audora.app import main; raise SystemExit(main())`); workflow on `windows-latest`: checkout, Python 3.11, `pip install -e ".[ui,dev]"`, `pytest -q`, `pyinstaller --noconfirm --windowed --name AUDORA --paths src packaging/run_audora.py`, run `Start-Process dist\AUDORA\AUDORA.exe -ArgumentList "--selftest" -Wait -PassThru` and fail if `ExitCode -ne 0`, then upload `dist/AUDORA` as artifact `AUDORA-windows`. README: how to download the artifact, run it, and what each style and target means.
- [ ] **Step 4: Run tests locally.** Run: `pytest -q`. Expected: all pass.
- [ ] **Step 5: Commit, then push once the repository exists.** `git add -A && git commit -m "add Windows build workflow and selftest"`. Pushing is **blocked until the owner creates the private GitHub repository `audora` and Claude is given access to it**; then `git remote add origin <url> && git push -u origin main`, and confirm the Actions run goes green and the `AUDORA-windows` artifact downloads.

---

## Handoff to the owner

After Task 13 the owner runs AUDORA on five of their own Suno tracks and listens at matched loudness (the A/B toggle does this). The style curves, the 9 dB back-off threshold, the harshness thresholds and the compression thresholds are starting values meant to be adjusted from what they hear; each lives in one constant (`STYLES`, `BACKOFF_CREST_DB`, `HARSH_FLOOR_DB`/`HARSH_FULL_DB`, the `+3.0` threshold offset in `plan_compression`).
