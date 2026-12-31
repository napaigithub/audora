# AUDORA Live Controls and Streaming Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild AUDORA's mastering engine as a continuous stream so the song plays through it live, add the manual correction panel whose knobs change the sound while playing, and fix the compressor's tonal shift.

**Architecture:** New package `audora.stream` holds stateful block processors (filters, EQ, crossover, compressor, de-harsh, saturation, stereo, limiter) assembled into one `StreamChain`; playback and export both run that chain. A `LivePlayer` renders ahead into a ring buffer feeding a sound-card output; the window talks to it through the Qt-free controller. The old offline stages are deleted at the end and `chain.master` is reimplemented on the stream, so there is one implementation.

**Tech Stack:** Python 3.11+, numpy, scipy, soundfile, PySide6, sounddevice (PortAudio), pytest, PyInstaller.

**Spec:** `docs/superpowers/specs/2026-12-15-audora-manual-controls-design.md` (builds on `2026-12-15-suno-mastering-app-design.md`)

## Global Constraints

- The same engine renders playback and export. Defaults must give today's automatic master, apart from the tone-neutral compression fix.
- Every knob changes what you hear within about a quarter of a second, with no clicks and no dropouts, including while dragging.
- Output must not depend on how the audio is cut into blocks: the same result for 256, 1024 or 4000 frames (within 1e-5).
- Stream block size 1024 frames; internal quantum `QUANTUM = 128`; knob ramps 30 ms; render-ahead buffer 200 ms (`LIVE_BUFFER_MS = 200.0`).
- Processing speed at least 10 times faster than real time; exporting a 4-minute song under 30 s.
- Loudness within 0.3 LU of target (accepted at 0.1 LU) and true peak never above the ceiling (-1 dBTP) at any knob setting. After a knob move, loudness is within 0.3 LU within 3 s; export is exact.
- Knob ranges (defaults all neutral): EQ Low/Mid/High -6 to +6 dB; Presence 0 to +6 dB; De-esser Amount 0 to 10 dB, Frequency 4000 to 10000 Hz (default 7000); Stereo -100 to +100 %; Compression -100 to +100 %; Character -1 to +1; Saturation -1 to +1; Loudness -20 to -6 LUFS.
- Supported sample rates 32000 to 96000 Hz; mono and stereo; originals never modified; no network use at run time; no LANDR code, models or branding.
- Windows is the packaged platform; the Windows build in GitHub Actions must stay green. If there is no usable audio output the app still opens and exports, and says so.
- Exports named `<name>_audora_<Style>_<target>LUFS.<ext>`, with `_custom` appended when any knob is changed.

## Review Focus

1. **Seek, pause and play at the edges:** seeking to 0, to the very end, past the end, and a 1-second track must not crash or play stale audio. [Task 12]
2. **Extreme knobs and silence after music:** every knob at both extremes, and music that ends in digital silence, give finite output under the ceiling. [Task 5, Task 9, Task 10]
3. **No audio device** (remote desktop, CI, no speakers): the app opens, exports work, and a clear message replaces playback. [Task 13, Task 16]
4. **Mono tracks and 32 kHz / 96 kHz tracks** work live and in export, with the sample rate preserved. [Task 9, Task 10, Task 12]
5. **Knob or track changes while a job runs, and closing during playback:** no stale masters, no crash, the sound stops cleanly. [Task 14, Task 16]

---

### Task 1: Stream core (blocks, ramps, stateful filter)

**Files:**
- Create: `src/audora/stream/__init__.py`, `src/audora/stream/core.py`, `tests/test_stream_core.py`

**Interfaces:**
- Consumes: `scipy.signal.sosfilt`.
- Produces (`audora.stream.core`):
  ```python
  QUANTUM = 128
  class Stage(Protocol):          # every stream stage
      latency: int                # frames the stage delays the signal
      def process(self, block: np.ndarray) -> np.ndarray   # float64 (n, ch), n % QUANTUM == 0, same shape out
      def reset(self) -> None
  class Ramp:
      def __init__(self, value: float, ramp_frames: int)
      def set(self, target: float) -> None        # starts a linear ramp from the current value
      def take(self, n: int) -> np.ndarray        # next n per-frame values (float64)
      value: float; target: float; active: bool
  class StreamSOS:                # stateful second-order-section filter, per channel
      def __init__(self, sos: np.ndarray, channels: int); latency = 0
      def process(self, block): ...; def reset(self): ...
      def set_sos(self, sos: np.ndarray) -> None  # new coefficients, state kept
  def run_stage(stage: Stage, samples: np.ndarray, chunk: int = 1024) -> np.ndarray
      # pads with zeros to a QUANTUM multiple, feeds `chunk`-sized pieces (chunk % QUANTUM == 0),
      # feeds `stage.latency` extra zero frames, drops the first `latency` outputs, returns exactly len(samples) frames
  ```

- [ ] **Step 1: Write the failing tests** in `tests/test_stream_core.py`:
  - `test_quantum_is_128`: `QUANTUM == 128`.
  - `test_ramp_is_linear_and_settles`: `Ramp(0.0, 100)`, `set(1.0)`; `take(50)[-1] == pytest.approx(0.5)`; the next `take(50)[-1] == 1.0`; `active` is False and `take(10)` is all 1.0; calling `set(0.0)` mid-ramp starts from the current value.
  - `test_stream_sos_matches_whole_file_filtering`: noise through `StreamSOS(design_biquad("peaking", 1000, 48000, 6.0, 1.0), 2)` in chunks of 128, 256 and 1024 equals `sosfilt(sos, noise, axis=0)` within 1e-12; after `reset()` the first chunk is identical to a fresh filter's.
  - `test_run_stage_trims_and_aligns_a_delaying_stage`: a test stage that delays by 5 frames, input of 1000 frames (not a multiple of 128) → output equals the input within 1e-12 and has length 1000.
  - `test_run_stage_rejects_unaligned_chunk`: `chunk=100` raises `ValueError`.
- [ ] **Step 2: Run to verify failure.** Run: `pytest tests/test_stream_core.py -v`. Expected: FAIL (ImportError `audora.stream`).
- [ ] **Step 3: Implement** `core.py`. `Ramp` is per-frame linear from value to target over `ramp_frames`. `StreamSOS` keeps `zi` shaped `(sections, channels, 2)` and calls `sosfilt(..., zi=...)`.
- [ ] **Step 4: Run tests.** Run: `pytest tests/test_stream_core.py -v`. Expected: PASS.
- [ ] **Step 5: Commit.** `git add src/audora/stream tests/test_stream_core.py && git commit -m "add stream core"`

### Task 2: Streaming EQ

**Files:** Create `src/audora/stream/eq.py`, `tests/test_stream_eq.py`

**Interfaces:**
- Consumes: `Stage`, `Ramp`, `StreamSOS`, `QUANTUM` (Task 1); `audora.dsp.eq.EqBand`; `audora.dsp.filters.design_biquad`.
- Produces:
  ```python
  class StreamEQ:
      def __init__(self, sr: int, channels: int, bands: Sequence[EqBand], highpass_hz: float = 25.0, ramp_ms: float = 30.0)
      latency = 0
      def set_gains(self, gains_db: Sequence[float]) -> None   # one per band, ramped linearly in dB
      def gains(self) -> tuple[float, ...]                     # current (mid-ramp) values
      def process(self, block): ...; def reset(self): ...
  ```
  A high-pass at `highpass_hz` comes first, then every band always runs (a zero-gain band is a flat section, so its state stays valid when its gain moves). Bands with `f0 >= 0.45 * sr` are inert. While any gain is ramping, process in sub-blocks of 32 frames, recomputing only the moving bands' coefficients each sub-block (`StreamSOS.set_sos`).

- [ ] **Step 1: Write the failing tests:**
  - `test_matches_the_offline_eq`: bands from `plan_eq(make_analysis(band_db=(0,0,0,0,-10,-20,-30)), (3,3,1,0,-1,-3,-6), 1.0)`; 5 s of `pink_noise`; `run_stage(StreamEQ(...))` equals `apply_bands(highpass_dc(x), bands).samples` within 1e-4.
  - `test_chunking_independent`: chunk 128 versus 4096 equal within 1e-9.
  - `test_zero_gains_leave_only_the_highpass`: all gains 0 equals `highpass_dc(x)` within 1e-9.
  - `test_gain_change_ramps_without_a_click`: 1 kHz sine at -20 dBFS, 2 s, one `EqBand("peaking", 1000, 0, 1.0)`; at frame 48000 call `set_gains([6.0])`; the largest sample-to-sample jump in the following 10 ms is at most 1.5 times the largest jump in the 10 ms before.
  - `test_ramp_reaches_the_target`: after 0.3 s the 1 kHz output level is 6.0 ± 0.2 dB above the input.
  - `test_other_sample_rates_and_mono`: `sr` 32000 and 96000, and 1 channel: finite output of the same shape.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL (ImportError).
- [ ] **Step 3: Implement** `StreamEQ` as described.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `git add src/audora/stream/eq.py tests/test_stream_eq.py && git commit -m "add streaming EQ"`

### Task 3: Crossover and streaming compressor

**Files:** Create `src/audora/stream/crossover.py`, `src/audora/stream/compressor.py`, `tests/test_stream_compressor.py`

**Interfaces:**
- Consumes: `StreamSOS`, `Ramp`, `QUANTUM`; `audora.dsp.filters.lr4_sos`; `audora.dsp.dynamics.BandComp` and `_split`.
- Produces:
  ```python
  class StreamCrossover3:                                   # crossover.py
      def __init__(self, sr: int, channels: int, f1: float, f2: float)
      def split(self, block: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]   # low, mid, high; low also passes the f2 all-pass so the three sum to an all-pass of the input
      def retune(self, f1: float, f2: float) -> None        # new corners, state kept
      def reset(self) -> None
  class StreamCompressor:                                   # compressor.py
      def __init__(self, sr: int, channels: int, comp: BandComp)
      latency = 0
      def set_params(self, comp: BandComp) -> None          # makeup_db is ramped over 30 ms
      last_gain_db: float                                   # reduction applied to the most recent block, >= 0
      def process(self, block): ...; def reset(self): ...
  ```
  Compressor algorithm: detector blocks of 32 frames; level is the larger of the current and previous block's peak (all channels linked); target reduction `max(level_db - threshold_db, 0) * (1 - 1/ratio)`; attack/release one-pole at control rate `sr / 32` (same constants as the offline `_gain_db`); the block's gain ramps linearly from the previous block's gain to the current one's across its 32 frames; makeup applied after.

- [ ] **Step 1: Write the failing tests:**
  - `test_split_matches_the_offline_split`: 3 s of noise through `StreamCrossover3(44100, 2, 200, 3000).split` in 128-frame blocks equals `dynamics._split(x, 44100, (200.0, 3000.0))` within 1e-9.
  - `test_bands_sum_to_an_allpass`: RMS of low+mid+high within 0.1 dB of the input's.
  - `test_static_compression_curve`: 1 kHz sine at -10 dBFS, `BandComp(-20, 4, 5, 100)`, 3 s; settled peak (last second) is -17.5 ± 0.3 dBFS.
  - `test_below_threshold_untouched`: sine at -30 dBFS, same settings; max difference < 1e-4.
  - `test_makeup_gain_is_applied`: `makeup_db=6` on the -30 dBFS sine gives +6.0 ± 0.1 dB.
  - `test_chunking_independent`: chunk 128 versus 4096 equal within 1e-9.
  - `test_mono_and_stereo_shapes`.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement** both modules as described.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `git add src/audora/stream tests/test_stream_compressor.py && git commit -m "add streaming crossover and compressor"`

### Task 4: Tone-neutral multiband compressor

**Files:** Modify `src/audora/stream/compressor.py`; Create `tests/test_stream_multiband.py`

**Interfaces:**
- Consumes: `StreamCrossover3`, `StreamCompressor` (Task 3); `audora.analysis.analyze`.
- Produces:
  ```python
  class StreamMultibandCompressor:
      def __init__(self, sr: int, channels: int, bands: Sequence[BandComp], crossovers_hz: tuple[float, float] = (200.0, 3000.0))
      latency = 0
      def set_bands(self, bands: Sequence[BandComp]) -> None       # exactly 3, else ValueError
      last_gain_db: float                                          # largest band reduction in the last block
      def process(self, block): ...; def reset(self): ...
  def measure_level_loss(samples: np.ndarray, sr: int, bands: Sequence[BandComp],
                         crossovers_hz: tuple[float, float] = (200.0, 3000.0)) -> list[float]
      # per band: 20*log10(RMS before / RMS after compression), with every makeup treated as 0; >= 0
  ```

- [ ] **Step 1: Write the failing tests** (signal: 10 s of `pink_noise(dbfs=-10)` with 8 kHz bursts of amplitude 0.2 for 50 ms every 0.5 s):
  - `test_ratio_one_preserves_level`: all bands ratio 1.0, makeup 0 → output RMS within 0.1 dB of the input's.
  - `test_wrong_band_count_raises`.
  - `test_compression_without_makeup_shifts_the_tone`: bands from `plan_compression(audio, analysis, STYLE)` (a stand-in with `comp_ratio=1.8`); the `analyze().band_db` difference at the 6 kHz and 12 kHz bands is below -1.0 dB. (Pins the defect.)
  - `test_makeup_from_measured_loss_is_tone_neutral`: the same bands with `makeup_db = measure_level_loss(...)`: every one of the seven `band_db` differences is within ±0.5 dB.
  - `test_measure_level_loss_is_non_negative_and_larger_for_the_peaky_band`.
  - `test_chunking_independent`: 128 versus 4096.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement.** `measure_level_loss` runs a scratch multiband instance with makeups zeroed and compares per-band RMS from `StreamCrossover3` before and after.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `git add src/audora/stream/compressor.py tests/test_stream_multiband.py && git commit -m "add tone-neutral multiband compressor"`

### Task 5: Streaming de-harsh (also the manual de-esser)

**Files:** Create `src/audora/stream/deharsh.py`, `tests/test_stream_deharsh.py`

**Interfaces:**
- Consumes: `StreamCrossover3`, `Ramp`, `QUANTUM`.
- Produces:
  ```python
  class StreamDeHarsh:
      def __init__(self, sr: int, channels: int, band_hz: tuple[float, float] = (5000.0, 14000.0), max_cut_db: float = 0.0)
      latency = 0
      def set_max_cut_db(self, db: float) -> None     # ramped 30 ms
      def set_band(self, lo_hz: float, hi_hz: float) -> None   # retunes the crossover, state kept
      current_cut_db: float                           # cut applied to the last hop, >= 0
      def process(self, block): ...; def reset(self): ...
  ```
  Causal design replacing the offline zero-phase one: split into low / mid (the band) / high with `StreamCrossover3(lo, hi)`; per hop of 64 frames compute the mid band's mean power; the "normal" level is a one-pole average with a 1 s time constant, started at the first hop's power; excess = `10*log10((p+1e-20)/(slow+1e-20))`; target cut `clip(excess - 3.0, 0, max_cut_db)`; attack 2 ms, release 50 ms at hop rate; gain applied to the mid band only, interpolated across the hop; output = low + gain*mid + high. `slow` and every log argument is clamped at zero or above (this is the fix for the NaN-after-silence bug found in review).

- [ ] **Step 1: Write the failing tests** (port of `tests/test_highs.py` signals via `from test_highs import _band_energy_db, _with_bursts` is not allowed; copy the two helpers into this test file):
  - `test_cuts_harsh_bursts_but_not_lows`: pink noise + 200 Hz tone + 8 kHz bursts, `max_cut_db=4`: 5–14 kHz energy down at least 1.5 dB, 150–250 Hz energy changes under 0.1 dB.
  - `test_clean_material_untouched`: 5–14 kHz energy changes under 0.5 dB.
  - `test_zero_cut_is_spectrally_flat`: `max_cut_db=0`: output RMS within 0.05 dB of the input's and each octave-band energy from 125 Hz to 16 kHz within 0.1 dB.
  - `test_silence_after_music_stays_finite[0-7]`: `music_then_silence(seed)` through `StreamDeHarsh(44100, 2, max_cut_db=4.0)` is finite (regression for the review's critical finding).
  - `test_cut_change_ramps_without_a_click`: `set_max_cut_db` from 0 to 6 mid-stream on bursty noise; the largest sample jump after is at most 1.5 times the largest before.
  - `test_set_band_retunes_and_stays_finite`: 4 kHz centre to 9 kHz mid-stream; finite and output RMS within 1 dB of the input's.
  - `test_chunking_independent`; `test_mono_and_other_sample_rates` (32000, 96000).
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement** `StreamDeHarsh` as described.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `git add src/audora/stream/deharsh.py tests/test_stream_deharsh.py && git commit -m "add streaming de-harsh"`

### Task 6: Streaming saturation and stereo

**Files:** Create `src/audora/stream/saturation.py`, `src/audora/stream/stereo.py`, `tests/test_stream_saturation_stereo.py`

**Interfaces:**
- Consumes: `Ramp`, `StreamSOS`, `QUANTUM`; `audora.dsp.filters.lr4_sos`.
- Produces:
  ```python
  class StreamSaturation:
      def __init__(self, sr: int, channels: int, amount: float = 0.0)
      latency: int                         # 2x oversampler delay in frames, constant even at amount 0
      def set_amount(self, amount: float) -> None   # 0..1, ramped 30 ms
      def process(self, block): ...; def reset(self): ...
  class StreamStereo:
      def __init__(self, sr: int, channels: int, width: float = 1.0, mono_below_hz: float = 120.0)
      latency = 0
      def set_width(self, width: float) -> None     # ramped 30 ms
      def process(self, block): ...; def reset(self): ...
  ```
  Saturation: drive `d = 3 * amount`; wet is `tanh(d*x)/d` through a 2x oversampler (63-tap Kaiser FIR up and down, stateful), dry is the input delayed by `latency`; output = `(1-m)*dry + m*wet` with `m = clip(d / 0.1, 0, 1)`, so amount 0 is exactly the delayed input. Stereo: mid/side; side scaled by `width` then high-passed with LR4 at `mono_below_hz`; mid goes through the matching LR4 low-pass + high-pass sum so panned instruments keep their place; mono input unchanged.

- [ ] **Step 1: Write the failing tests:**
  - `test_saturation_zero_is_the_delayed_input`: `run_stage` output equals the input within 1e-9.
  - `test_saturation_adds_harmonics_without_a_level_jump`: 1 kHz sine at -12 dBFS, amount 0.5: 3 kHz component above -60 dBc and RMS within 1 dB of the input's.
  - `test_amount_change_ramps_without_a_click`.
  - `test_width_one_and_no_bass_mono_is_identity` (`mono_below_hz=0`): within 1e-5.
  - `test_bass_made_mono`: left 60 Hz, right inverted: side energy down at least 20 dB.
  - `test_panned_instruments_keep_their_side[300 Hz: leak below -25 dB; 1000 Hz: below -40 dB]`.
  - `test_width_scales_side_above_1khz`: pink noise, width 1.2: side/mid ratio above 1 kHz up 1.58 ± 0.3 dB.
  - `test_mono_input_unchanged_by_stereo`; `test_chunking_independent` for both.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement** both stages as described.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `git add src/audora/stream tests/test_stream_saturation_stereo.py && git commit -m "add streaming saturation and stereo"`

### Task 7: Streaming true-peak limiter

**Files:** Create `src/audora/stream/limiter.py`, `tests/test_stream_limiter.py`

**Interfaces:**
- Consumes: `Stage`, `QUANTUM`; `audora.loudness.true_peak_envelope`, `true_peak_dbtp`.
- Produces:
  ```python
  class StreamLimiter:
      def __init__(self, sr: int, channels: int, ceiling_dbtp: float = -1.0, lookahead_ms: float = 5.0, release_ms: float = 80.0)
      latency: int                         # 2 * round(lookahead_ms * 1e-3 * sr)
      def set_ceiling(self, ceiling_dbtp: float) -> None
      max_gain_reduction_db: float         # largest reduction since reset_stats(), >= 0
      def reset_stats(self) -> None
      def process(self, block): ...; def reset(self): ...
  ```
  Algorithm: keep a rolling buffer of the input (with enough history and look-ahead for the 4x oversampling filter, at least 64 frames each side) and of the gain-needed curve; compute the true-peak envelope with `true_peak_envelope`, `needed = min(1, ceiling / max(env, env shifted by one))`, then `gain = uniform_filter1d(minimum_filter1d(needed, 2L+1), 2L+1)`; emit only frames whose full +-2L neighbourhood is in the buffer. Release recursion over blocks of 16 frames is carried as state. After applying the gain, verify the emitted block's true peak with the same envelope code and, if above the ceiling, scale that block down by the overshoot with a 16-frame ramp.

- [ ] **Step 1: Write the failing tests** (the offline limiter tests, run through `run_stage` with a 44.1 kHz default):
  - `test_never_exceeds_the_ceiling_on_loud_noise`: pink noise at +3 dBFS peak: `true_peak_dbtp <= -1.0 + 0.01`.
  - `test_intersample_peak_handled`: 12 kHz sine at 48 kHz, phase pi/4, doubled in level.
  - `test_custom_ceiling_respected`: ceiling -3.
  - `test_below_ceiling_untouched`: sine at -10 dBFS: difference below 1e-4 and `max_gain_reduction_db < 0.01`.
  - `test_reports_gain_reduction`: sine at +5 dBFS: between 5.5 and 8.0.
  - `test_gain_recovers_after_a_transient`: sine at -20 dBFS with a +1.5 click at 1 s: back within 1e-3 of the input from 3 s on.
  - `test_over_full_scale_input_is_finite_and_safe`: noise at +12 dBFS.
  - `test_latency_value`: `StreamLimiter(44100, 2).latency == 2 * round(0.005 * 44100)`.
  - `test_chunking_independent`: 128 versus 4096 within 1e-9; mono; silence passes through.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement** `StreamLimiter` as described.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `git add src/audora/stream/limiter.py tests/test_stream_limiter.py && git commit -m "add streaming limiter"`

### Task 8: Tweaks and knob mapping

**Files:** Create `src/audora/stream/tweaks.py`, `tests/test_tweaks.py`

**Interfaces:**
- Consumes: `audora.dsp.eq.EqBand`; `audora.styles.Style`; `audora.chain.MasterSettings`.
- Produces:
  ```python
  KNOB_RANGES: dict[str, tuple[float, float]]     # field name -> (minimum, maximum), from the Global Constraints
  @dataclass(frozen=True)
  class Tweaks:
      eq_low_db: float = 0.0; eq_mid_db: float = 0.0; eq_high_db: float = 0.0; presence_db: float = 0.0
      deess_amount_db: float = 0.0; deess_freq_hz: float = 7000.0
      stereo_pct: float = 0.0; compression_pct: float = 0.0; character: float = 0.0; saturation: float = 0.0
      loudness_lufs: float | None = None
      def clamped(self) -> "Tweaks"
      @property is_default: bool
  @dataclass(frozen=True)
  class StageParams:
      manual_eq: tuple[EqBand, ...]            # low shelf 120 Hz (Q 0.707), bell 600 Hz (Q 0.7), high shelf 6000 Hz (Q 0.707), presence bell 3200 Hz (Q 0.9)
      comp_strength: float                     # 0 .. 2
      attack_scale: float; release_scale: float
      saturation: float                        # 0 .. 1
      width: float
      deess_cut_db: float; deess_band_hz: tuple[float, float]
      target_lufs: float
  def params_for(style: Style, settings: MasterSettings, auto_comp_strength: float, tweaks: Tweaks, sr: int) -> StageParams
  def settings_tag(style_name: str, target_lufs: float, tweaks: Tweaks) -> str   # "_Balanced_-14LUFS" (+ "_custom")
  ```
  Mapping: `comp_strength = clip(auto_comp_strength + compression_pct/100, 0, 2)` (the compressor ratio is `1 + (style.comp_ratio - 1) * comp_strength`); `attack_scale = 2**character`, `release_scale = 2**-character`; `saturation = clip(style.saturation + 0.5 * tweak, 0, 1)`; width: with `s = stereo_pct/100`, `style.width + s*(2 - style.width)` for `s >= 0`, `style.width * (1 + s)` below; de-esser band `(f/1.5, min(f*1.5, 0.9*sr/2))`; target is `tweaks.loudness_lufs` or `settings.target_lufs`. `settings_tag` formats the target with `:g` (`-14`, `-9.5`) and the style name capitalised.

- [ ] **Step 1: Write the failing tests:**
  - `test_defaults_are_neutral`: `Tweaks().is_default`; any one field changed is not default.
  - `test_clamped_limits_each_field`: `Tweaks(eq_low_db=99, deess_freq_hz=1, stereo_pct=-500).clamped()` equals `Tweaks(eq_low_db=6, deess_freq_hz=4000, stereo_pct=-100)`.
  - `test_default_params_equal_the_style`: `params_for(STYLES["balanced"], MasterSettings(), 1.0, Tweaks(), 44100)` gives width 1.05, saturation 0.25, `comp_strength` 1.0, scales 1.0, `deess_cut_db` 0, target -14, and every manual EQ band gain 0.
  - `test_stereo_mapping`: +100 % -> 2.0, -100 % -> 0.0, +50 % with width 1.05 -> 1.525.
  - `test_compression_mapping`: -100 % -> 0 (ratio 1.0), +100 % -> 2.0 (ratio 2.6 with style ratio 1.8); with `auto_comp_strength=0.0`, +100 % gives 1.0.
  - `test_character_and_saturation_mapping`: character +1 -> attack_scale 2.0, release_scale 0.5; saturation +1 -> 0.75; -1 -> 0.0.
  - `test_manual_eq_bands`: low +6 gives `EqBand("lowshelf", 120.0, 6.0, 0.707)`; mid `EqBand("peaking", 600.0, g, 0.7)`; high `EqBand("highshelf", 6000.0, g, 0.707)`; presence `EqBand("peaking", 3200.0, g, 0.9)`.
  - `test_deesser_band_and_loudness_override`: freq 6000 at 44100 -> `(4000.0, 9000.0)`; at 32000 the upper edge is 14400.0; `loudness_lufs=-11` overrides the target.
  - `test_settings_tag`: `settings_tag("balanced", -14.0, Tweaks()) == "_Balanced_-14LUFS"`; with `Tweaks(presence_db=2)` it ends `"_custom"`; `-9.5` gives `"_Open_-9.5LUFS"` for style `open`.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement** `tweaks.py`.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `git add src/audora/stream/tweaks.py tests/test_tweaks.py && git commit -m "add tweaks and knob mapping"`

### Task 9: Track plan and the stream chain

**Files:** Create `src/audora/stream/plan.py`, `src/audora/stream/chain.py`, `tests/test_stream_chain.py`

**Interfaces:**
- Consumes: Tasks 1-8; `audora.analysis.analyze`; `audora.dsp.eq.plan_eq`; `audora.dsp.dynamics.plan_compression, BACKOFF_CREST_DB`; `audora.dsp.highs.scale_deharsh`; `audora.chain._analyze_reference`.
- Produces:
  ```python
  @dataclass(frozen=True)
  class TrackPlan:                                   # plan.py
      sr: int; channels: int; style: Style; settings: MasterSettings
      before: Analysis
      eq_bands: tuple[EqBand, ...]                   # automatic EQ (style target, or the reference's tone)
      comp_bands: tuple[BandComp, ...]               # thresholds/times from plan_compression, makeup_db 0.0
      comp_strength: float                           # 1.0, or 0.0 when the track is already limited (crest < BACKOFF_CREST_DB)
      deharsh_cut_db: float                          # scale_deharsh(before, style.max_deharsh_db)
      target_lufs: float                             # the reference's loudness when a reference is used
      warnings: tuple[str, ...]                      # reference note, poor mono compatibility
  def build_plan(audio: Audio, settings: MasterSettings, reference: Audio | None = None) -> TrackPlan
      # raises ValueError "Track too short or silent..." / unknown style, exactly like master() does today
  class StreamChain:                                 # chain.py
      def __init__(self, plan: TrackPlan, tweaks: Tweaks = Tweaks(), gain_db: float = 0.0)
      latency: int                                   # (QUANTUM - 1) + saturation.latency + limiter.latency
      def process(self, block: np.ndarray) -> np.ndarray     # any n frames in (float32), the same n out, delayed by `latency`
      def set_tweaks(self, tweaks: Tweaks) -> None           # thread-safe, applied at the next quantum, ramped
      def set_gain_db(self, gain_db: float) -> None          # ramped 100 ms
      def set_makeups_db(self, makeups: Sequence[float]) -> None   # compressor band make-up, ramped
      def reset(self) -> None
      max_gain_reduction_db: float                   # limiter; reset_stats() resets it
      def reset_stats(self) -> None
  def render_chain(chain: StreamChain, audio: Audio, chunk: int = 4096,
                   progress: Callable[[int, int], None] | None = None,
                   cancel: Callable[[], bool] | None = None) -> Audio
      # feeds audio then `latency` zeros, drops the first `latency` frames; same length as the input; stops early if cancel() is true
  ```
  Chain order: `StreamEQ` (high-pass 25 Hz; bands = 7 automatic then the 4 manual, gains ramped) -> `StreamMultibandCompressor` (bands from the plan with ratio `1 + (style.comp_ratio - 1) * comp_strength`, times scaled) -> `StreamDeHarsh` (automatic, `deharsh_cut_db`) -> manual `StreamDeHarsh` (de-esser band and amount) -> `StreamSaturation` -> `StreamStereo` -> gain -> `StreamLimiter`. A front re-blocker makes every `process` call accept any n: it primes `QUANTUM - 1` zero frames of output, then always returns exactly n frames. The ratio, scales, saturation, width, de-esser and EQ trims come from `params_for(...)`.

- [ ] **Step 1: Write the failing tests** (6 s of `fake_song` unless stated):
  - `test_plan_makes_the_same_decisions_as_the_offline_master`: `eq_bands == tuple(plan_eq(analyze(x), style.target_db, style.eq_strength))`; `comp_strength` is 1.0 for the fake song and 0.0 for a loud input (copy the `_loud_input` helper from `tests/test_chain.py` into this file); with a reference, `eq_bands` come from the reference's `band_db` and `target_lufs` equals its loudness.
  - `test_plan_errors_match_the_offline_master`: silent, 0.5 s and unknown style all raise `ValueError` with the same messages as before.
  - `test_output_independent_of_chunking`: `process` in 256, 1024 and 4000 frame pieces gives the same samples within 1e-5.
  - `test_latency_is_the_sum_of_its_parts`.
  - `test_knobs_at_default_are_the_plain_chain`: `StreamChain(plan, Tweaks())` and a chain whose tweaks were set to `Tweaks()` after construction give identical output.
  - `test_a_knob_move_is_heard_smoothly`: steady pink noise 4 s; at 2 s `set_tweaks(Tweaks(eq_high_db=6))`: the 6–14 kHz energy of the last second is at least 4 dB above the first second's, and the largest sample jump around the change is at most 2 times the usual.
  - `test_extreme_knobs_stay_finite_and_under_the_ceiling`: all-minimum and all-maximum `Tweaks` with `gain_db=+10`: finite, true peak <= -1.0 + 0.01, for stereo, mono, 32000 Hz and 96000 Hz.
  - `test_music_then_digital_silence_is_finite[0-3]`.
  - `test_speed_at_least_10x_real_time`: 30 s of 48 kHz stereo through default `process` in 1024-frame blocks takes under 3 s (under 6 s when the environment variable `CI` is set, for slower build machines).
  - `test_render_chain_keeps_length_and_can_be_cancelled`: output frames == input frames; `cancel=lambda: True` returns a shorter-or-equal, finite result without raising.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement** `plan.py` (reuse `_analyze_reference` and the offline planners) and `chain.py`.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `git add src/audora/stream tests/test_stream_chain.py && git commit -m "add track plan and stream chain"`

### Task 10: Calibration, loudness solving and rendering to target

**Files:** Create `src/audora/stream/render.py`, `tests/test_stream_render.py`

**Interfaces:**
- Consumes: Task 9; `audora.chain.MasterSettings, MasterResult`; `audora.analysis.analyze`; `audora.loudness.integrated_lufs`.
- Produces:
  ```python
  EXCERPT_SECONDS = 60.0
  @dataclass(frozen=True)
  class PreparedTrack:
      plan: TrackPlan; tweaks: Tweaks
      makeups_db: tuple[float, float, float]     # compressor band make-up that keeps the tone neutral
      gain_db: float                             # loudness gain before the limiter for `tweaks`
      excerpt: tuple[int, int]                   # frame range of the loudest EXCERPT_SECONDS
      excerpt_lufs: float                        # master loudness of the excerpt at gain_db
  def find_excerpt(audio: Audio, seconds: float = EXCERPT_SECONDS) -> tuple[int, int]
  def prepare_track(audio: Audio, settings: MasterSettings, tweaks: Tweaks = Tweaks(),
                    reference: Audio | None = None, progress=None, cancel=None) -> PreparedTrack
      # build_plan; makeups via measure_level_loss on the excerpt; gain solved on the WHOLE track (secant, at most 3 passes, accepted within 0.1 LU)
  def refresh(audio: Audio, prepared: PreparedTrack, tweaks: Tweaks, seconds: float = EXCERPT_SECONDS) -> PreparedTrack
      # fast: new makeups on the excerpt, gain shifted by the loudness change measured on the first `seconds` of the excerpt (old tweaks versus new); a loudness_lufs change shifts the gain by exactly the difference in target
  def render_to_target(audio: Audio, settings: MasterSettings, tweaks: Tweaks = Tweaks(),
                       reference: Audio | None = None, prepared: PreparedTrack | None = None,
                       progress=None, cancel=None) -> MasterResult
      # exact: passes until within 0.1 LU (max 3) and returns the audio of the accepted pass; warnings as master() has them today
  ```
  Warnings text is unchanged: `"Target {x:g} LUFS needs heavy limiting; dynamics will be reduced"` when the limiter's `max_gain_reduction_db` exceeds 6.0, `"... is not reachable under the ... dBTP ceiling; got ..."` when still more than 0.3 LU away, the mono-compatibility warning, and the reference note. The result is never returned with non-finite samples (`RuntimeError("Mastering produced invalid audio ...")`).

- [ ] **Step 1: Write the failing tests** (these are the behaviours of today's `tests/test_chain.py`, now on the stream):
  - `test_hits_target_and_ceiling[-14.0, -11.0]` on `fake_song(20)`: `abs(after.loudness_lufs - target) <= 0.3`, true peak <= -0.99.
  - `test_default_settings_give_no_warnings_on_ordinary_music`.
  - `test_loud_target_keeps_the_ceiling_and_warns_when_unreachable`; `test_warns_when_target_needs_heavy_limiting` (sparse clicks, -9 target).
  - `test_already_loud_input_is_attenuated_not_crushed` and `test_already_loud_not_pushed_harder` (`after.crest_db >= before.crest_db - 1.0`).
  - `test_mono_stays_mono`; `test_sample_rates_preserved[32000, 96000]`; `test_over_full_scale_input`; `test_music_then_digital_silence_masters_cleanly[0-3]` (finite, silent tail under 1e-3, loudness within 0.3).
  - `test_silent_or_short_raises` ("too short or silent"); `test_unknown_style_raises`; `test_warns_on_poor_mono_compatibility`; `test_original_not_mutated`.
  - `test_reference_sets_loudness_and_tone`: reference at -11 LUFS lands within 0.3 of -11; a bright reference raises the 12 kHz band against no reference.
  - `test_compression_does_not_change_tone`: on pink noise with strong 8 kHz bursts, mastering with default tweaks versus `compression_pct=-100` at the same target: every one of the seven `band_db` values differs by at most 0.7 dB.
  - `test_refresh_tracks_the_loudness_change_of_a_knob`: `refresh` with `Tweaks(eq_low_db=6)` on a bass-poor song; then a whole-track `StreamChain` render at the refreshed `gain_db` lands within 0.5 LU of the target; with `Tweaks(loudness_lufs=-11)` the gain rises by exactly 3.0 dB relative to the -14 preparation.
  - `test_find_excerpt_picks_the_loud_part`: a song whose second half is 10 dB louder returns a range inside the second half; for a track shorter than 60 s it covers the whole track.
  - `test_manual_check_note`: (not a test; see step 5) the check on the owner's song.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement** `render.py`. Each pass builds a fresh `StreamChain(plan, tweaks, gain_db)`, calls `set_makeups_db(prepared makeups)`, then `render_chain`.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit, then run the manual check on the real song (not committed).** `git add src/audora/stream/render.py tests/test_stream_render.py && git commit -m "add calibration, loudness solving and render to target"`. Then render the owner's `No_More_Borrowed_Names.mp3` at the Streaming setting through `render_to_target` and compare per-band changes with the original: no band should move more than about 1 dB from what the automatic EQ plan intends (the old master moved 12 kHz by -2.3 dB). Record the numbers in the ledger.

### Task 11: Live meters

**Files:** Create `src/audora/play/__init__.py`, `src/audora/play/meters.py`, `tests/test_meters.py`

**Interfaces:**
- Consumes: `StreamSOS`; `audora.loudness._k_weighting_sos`.
- Produces:
  ```python
  class StreamLoudness:
      def __init__(self, sr: int, channels: int)
      def process(self, block: np.ndarray) -> None       # K-weighted energy kept for the last 3 s
      momentary_lufs: float                              # last 400 ms; -inf until 400 ms have passed or when silent
      short_term_lufs: float                             # last 3 s; -inf until 3 s of audio
      def reset(self) -> None
  def spectrum_curve(samples: np.ndarray, sr: int, points: int = 96) -> tuple[np.ndarray, np.ndarray]
      # (frequencies, dB), log-spaced 20 Hz to 20 kHz (capped at 0.45 * sr), Hann-windowed FFT of the last 4096 frames of the mono mix, smoothed over 1/6 octave
  ```

- [ ] **Step 1: Write the failing tests:**
  - `test_steady_sine_reads_its_loudness`: stereo 997 Hz at -20 dBFS, 4 s in blocks of 1024: both readings within 0.2 of -20.0.
  - `test_chunking_independent`.
  - `test_silence_and_short_input_read_minus_inf`.
  - `test_spectrum_peaks_at_the_tone`: a 1 kHz sine: the maximum of the curve is within 8 % of 1000 Hz; the curve has `points` entries and finite values.
  - `test_spectrum_of_pink_noise_slopes_about_minus_3_db_per_octave`: between 100 Hz and 10 kHz, within 1.5 dB per octave.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement** `meters.py`.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `git add src/audora/play tests/test_meters.py && git commit -m "add live meters"`

### Task 12: Live player

**Files:** Create `src/audora/play/ring.py`, `src/audora/play/output.py`, `src/audora/play/player.py`, `tests/test_player.py`

**Interfaces:**
- Consumes: Tasks 9, 10, 11.
- Produces:
  ```python
  LIVE_BUFFER_MS = 200.0
  class RingBuffer:                                  # ring.py; single producer, single consumer, thread-safe
      def __init__(self, channels: int, capacity_frames: int)
      def write(self, x: np.ndarray) -> int           # frames accepted (may be fewer than len(x))
      def read(self, n: int) -> np.ndarray | None     # exactly n frames, or None if fewer are available
      available: int; free: int
      def clear(self) -> None
  class AudioOutput(Protocol):                       # output.py
      sr: int; channels: int
      def start(self, pull: Callable[[int], np.ndarray]) -> None    # pull(n) -> (n, channels) float32, never blocks
      def stop(self) -> None
  class FakeOutput:                                  # for tests and the no-device case
      def __init__(self, sr: int, channels: int)
      def start(self, pull): ...; def stop(self): ...
      def read(self, frames: int) -> np.ndarray       # what a sound card would play: calls pull
  @dataclass(frozen=True)
  class MeterReading:                                # player.py
      momentary_lufs: float; short_term_lufs: float; true_peak_dbtp: float; gain_reduction_db: float
      spectrum_master: tuple[np.ndarray, np.ndarray]; spectrum_original: tuple[np.ndarray, np.ndarray]
  class LivePlayer:
      def __init__(self, audio: Audio, prepared: PreparedTrack, output: AudioOutput, block: int = 1024, buffer_ms: float = LIVE_BUFFER_MS)
      state: str                                     # "stopped" | "playing" | "paused" | "ended"
      def play(self) -> None; def pause(self) -> None
      def seek(self, seconds: float) -> None         # clamped to [0, duration]
      position_s: float; duration_s: float; underruns: int
      def set_tweaks(self, tweaks: Tweaks, prepared: PreparedTrack | None = None) -> None   # knobs now; refreshed makeups and gain when `prepared` is given
      def set_bypass(self, on: bool) -> None         # crossfades 20 ms to the original, aligned to the chain's latency
      def set_gain_match(self, on: bool) -> None     # original scaled by (the track's target loudness - plan.before.loudness_lufs) dB, output clipped to +-1, instead of its own level
      def meters(self) -> MeterReading
      def close(self) -> None                        # stops the render thread within 1 s; idempotent
  ```
  A render thread keeps the ring buffer filled to `buffer_ms` by calling the chain `block` frames at a time; the output callback only reads the ring (zeros and `underruns += 1` if empty). The first `latency` output frames after play or seek are discarded so output frame i is chain output for input frame i. Seek resets the chain and feeds 0.3 s of the audio before the target as a silent preroll. Reaching the end plays the chain's tail then sets `state = "ended"`. Knob changes go through a thread-safe mailbox read by the render thread.

- [ ] **Step 1: Write the failing tests** (`FakeOutput.read` pulling manually; a prepared 10 s `fake_song` unless stated):
  - `test_ring_buffer_round_trip_and_underrun`: write/read returns the same frames; `read` of more than available returns `None`; `clear()` empties it.
  - `test_plays_exactly_what_the_chain_renders`: `play()`, read 5 s; equals `render_chain(StreamChain(prepared.plan, prepared.tweaks, prepared.gain_db), audio)` for the same frames within 1e-5.
  - `test_pause_stops_and_play_resumes`: after `pause()` the output is silence and `position_s` stops; `play()` continues from the same point.
  - `test_seek`: `seek(3.0)` -> `position_s` within 0.05 of 3.0, and the next 2 s match the offline render from 3.3 s onward within 1e-3 RMS (preroll settles).
  - `test_edges`: `seek(0)`, `seek(-5)` clamps to 0; `seek(1e9)` clamps to the end and `state` becomes `"ended"` with silent output; a 1.2 s track plays to `"ended"`; `play()` at the end restarts from 0.
  - `test_a_knob_is_heard_within_a_quarter_second`: steady noise track; `set_tweaks(Tweaks(eq_high_db=6))`; within 0.3 s of output read (the 200 ms already buffered plus one block) the 6–14 kHz energy is at least 4 dB above the earlier level.
  - `test_bypass_plays_the_original_at_its_level`: after the 20 ms crossfade the output equals the original (aligned) within 1e-4; with `set_gain_match(True)` its short-term loudness is within 0.3 LU of the master's (the track's target).
  - `test_no_dropouts_while_another_thread_is_busy`: a second thread runs a CPU-heavy loop; reading 3 s of audio in 5 ms steps with sleeps gives `underruns == 0`.
  - `test_close_stops_the_thread_and_is_idempotent`: after `close()` no player threads remain alive within 1 s; a second `close()` does nothing.
  - `test_meters_report_levels_and_spectra`: after 4 s of playback, `momentary_lufs` is finite and within 6 LU of the offline integrated loudness; spectrum arrays have 96 points.
  - `test_mono_and_other_sample_rates_play`: 1 channel and 32000 Hz tracks play without error.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement** the three modules.
- [ ] **Step 4: Run tests.** Expected: PASS (run the file three times; the no-dropout test must not be flaky).
- [ ] **Step 5: Commit.** `git add src/audora/play tests/test_player.py && git commit -m "add live player"`

### Task 13: Sound-card output with a graceful fallback

**Files:** Modify `src/audora/play/output.py`, `pyproject.toml`; Create `tests/test_sounddevice_output.py`

**Interfaces:**
- Consumes: `AudioOutput`, `FakeOutput` (Task 12).
- Produces:
  ```python
  class SoundDeviceOutput:
      def __init__(self, sr: int, channels: int, device: int | str | None = None)
      def start(self, pull): ...; def stop(self): ...
  def open_output(sr: int, channels: int) -> tuple[AudioOutput | None, str | None]
      # (output, None) when a sound card can be opened; (None, "<plain message>") otherwise: sounddevice or PortAudio missing,
      # no output device, or the stream cannot open. Never raises.
  ```
  `sounddevice` is imported lazily inside these functions (importing it raises `OSError` where PortAudio is absent). Add `sounddevice` to the `ui` extra in `pyproject.toml`.

- [ ] **Step 1: Write the failing tests** (inject a fake `sounddevice` into `sys.modules` with `monkeypatch`):
  - `test_callback_fills_the_buffer_from_pull`: the fake `OutputStream` records its callback; calling it with a zero-filled `outdata` of 512 frames fills it from `pull(512)`.
  - `test_short_pull_is_padded_with_silence`.
  - `test_open_output_reports_missing_library`: `import sounddevice` raising `OSError("PortAudio library not found")` -> `(None, message)` where the message mentions audio output and does not contain a traceback.
  - `test_open_output_reports_no_device`: the fake `query_devices` returns no output devices -> `(None, "No audio output device was found")`.
  - `test_open_output_reports_a_stream_that_cannot_open`: the fake stream raising `sd.PortAudioError` -> `(None, message)`.
  - `test_open_output_success`: returns a `SoundDeviceOutput` and `None`.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement** `SoundDeviceOutput` (a `sounddevice.OutputStream` with `dtype="float32"`, `blocksize=0`, callback calling `pull`) and `open_output`.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `git add src/audora/play/output.py pyproject.toml tests/test_sounddevice_output.py && git commit -m "add sound card output with graceful fallback"`

### Task 14: Undo history and per-track tweaks in the controller

**Files:** Create `src/audora/ui/history.py`, `tests/test_history.py`; Modify `src/audora/ui/controller.py`, `tests/test_controller.py`

**Interfaces:**
- Consumes: `Tweaks`, `PreparedTrack`, `prepare_track`, `refresh`.
- Produces:
  ```python
  class History:                                     # history.py
      def __init__(self, initial: Tweaks, limit: int = 100)
      current: Tweaks; can_undo: bool; can_redo: bool
      def begin_gesture(self) -> None; def end_gesture(self) -> None
      def push(self, tweaks: Tweaks) -> None         # inside a gesture only the final value becomes one step
      def undo(self) -> Tweaks; def redo(self) -> Tweaks
  # TrackItem gains: tweaks: Tweaks; history: History; prepared: PreparedTrack | None
  # AppController gains:
  def set_tweaks(self, index: int, tweaks: Tweaks, record: bool = True) -> None   # clamps; records in history; drops this track's old master only
  def undo(self, index: int) -> Tweaks; def redo(self, index: int) -> Tweaks; def reset_tweaks(self, index: int) -> Tweaks
  def prepare(self, index: int, progress=None, cancel=None) -> PreparedTrack      # cached; style, target or reference change clears it
  def refresh(self, index: int, tweaks: Tweaks, seconds: float = 60.0) -> PreparedTrack
  ```
  `master_all` and `export` use each track's own `tweaks` (wired through `chain.master` in Task 17; until then they ignore them).

- [ ] **Step 1: Write the failing tests:**
  - `test_history_undo_redo`: push a, b, c; undo -> b; undo -> a; redo -> b; a new push after an undo clears redo; `can_undo`/`can_redo` track the state; undo at the start returns the initial value.
  - `test_a_gesture_is_one_step`: `begin_gesture()`, 20 pushes, `end_gesture()`: one undo returns to the value before the gesture.
  - `test_history_limit`: 150 pushes keep at most 100 undo steps.
  - `test_reset_is_undoable`: `reset_tweaks` returns `Tweaks()` and undo restores the previous knobs.
  - `test_tweaks_are_per_track_and_only_drop_that_tracks_master`: two mastered tracks; `set_tweaks(0, ...)` clears track 0's `mastered_path` and keeps track 1's.
  - `test_set_tweaks_clamps_out_of_range_values`.
  - `test_tweak_change_during_mastering_drops_the_in_flight_result`: change one track's tweaks from inside a spy on `master` while `master_all` runs; no track ends up marked mastered with the stale result and no stray file remains in the working folder (`set_tweaks` bumps the same generation counter that `set_style` does).
  - `test_prepare_is_cached_and_cleared_by_a_style_change`: a second `prepare` returns the same object; `set_style` clears it.
  - `test_refresh_uses_the_new_tweaks`: `refresh(0, Tweaks(loudness_lufs=-11)).gain_db` is 3.0 above the -14 preparation (the target override).
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement** `history.py` and the controller additions (small 6 s tracks in tests).
- [ ] **Step 4: Run tests.** Run: `QT_QPA_PLATFORM=offscreen pytest tests/test_history.py tests/test_controller.py -v`. Expected: PASS.
- [ ] **Step 5: Commit.** `git add src/audora/ui tests && git commit -m "add undo history and per-track tweaks"`

### Task 15: Control panel widgets

**Files:** Create `src/audora/ui/knob.py`, `src/audora/ui/panel.py`, `src/audora/ui/spectrum.py`, `tests/test_panel.py`

**Interfaces:**
- Consumes: `Tweaks`, `KNOB_RANGES`, `MeterReading`.
- Produces (all Qt):
  ```python
  class Knob(QWidget):                               # a QDial with a title, value readout and unit
      valueChanged = Signal(float); gestureStarted = Signal(); gestureEnded = Signal()
      def __init__(self, title: str, minimum: float, maximum: float, default: float, decimals: int = 1, unit: str = "")
      def value(self) -> float; def setValue(self, v: float) -> None    # setValue does not emit
      def reset(self) -> None                        # back to default, emits; also on double-click
  class MeterBar(QWidget):
      def set_value(self, value_db: float) -> None; text: str       # e.g. "-9.2 LUFS" or "-1.0 dBTP"; "-inf" shown as "--"
  class SpectrumView(QWidget):
      def set_curves(self, original: tuple[np.ndarray, np.ndarray], master: tuple[np.ndarray, np.ndarray]) -> None
  class ControlPanel(QWidget):
      tweaksChanged = Signal(object)                 # a Tweaks, emitted while dragging
      gestureStarted = Signal(); gestureEnded = Signal()
      undoRequested = Signal(); redoRequested = Signal(); resetRequested = Signal()
      bypassToggled = Signal(bool); gainMatchToggled = Signal(bool)
      def knob(self, field: str) -> Knob             # field is a Tweaks field name
      stereo_slider: QSlider; undo_button; redo_button; reset_button; bypass_button; gain_match_button
      lufs_meter: MeterBar; peak_meter: MeterBar; spectrum: SpectrumView
      def set_tweaks(self, tweaks: Tweaks) -> None   # no signals (used by undo and redo)
      def set_default_loudness(self, lufs: float) -> None   # the Loudness knob's detent is the current global target; at the detent it emits loudness_lufs=None
      def set_meters(self, reading: MeterReading) -> None
      def set_enabled_for_playback(self, on: bool) -> None
  ```
  Layout as in the spec: groups EQUALIZER (Low, Mid, High), PRESENCE, DE-ESSER (Amount, Frequency), STEREO FIELD (slider Focus to Wide with a "42% Wide" style label), DYNAMICS (Compression, Character, Saturation), LOUDNESS (large knob with the LUFS and peak meters), plus Gain Match, Bypass, Undo, Redo, Reset.

- [ ] **Step 1: Write the failing tests** (offscreen):
  - `test_knob_maps_range_and_resets_on_double_click`: `Knob("Low", -6, 6, 0, 1, "dB")`; `setValue(3.2)` reads back 3.2 within 0.05 without a signal; `reset()` emits `valueChanged(0.0)`; a simulated double-click resets.
  - `test_knob_gesture_signals`: pressing and releasing the dial emits `gestureStarted` then `gestureEnded`.
  - `test_every_tweaks_field_has_a_control`: for each field in `KNOB_RANGES`, `panel.knob(field)` (or the stereo slider) exists and its range equals `KNOB_RANGES[field]`.
  - `test_moving_a_knob_emits_the_whole_tweaks_value`: changing the Low knob emits `Tweaks(eq_low_db=x)`; two changes accumulate.
  - `test_set_tweaks_does_not_emit`.
  - `test_loudness_knob_is_none_at_its_default`: with `set_default_loudness(-14)` the knob at -14 yields `Tweaks.loudness_lufs is None`; moved to -11 yields -11.0.
  - `test_stereo_slider_label`: 42 % shows "42% Wide"; -30 % shows "30% Focus"; 0 shows "Style default".
  - `test_buttons_emit`: undo, redo, reset, bypass (checkable, emits the state), gain match.
  - `test_meters_text`: `-9.2 LUFS`, `-1.0 dBTP`, and `--` for minus infinity.
  - `test_spectrum_view_paints`: `set_curves` with two 96-point curves and `grab()` returns a non-empty image.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement** the widgets (`QDial` scaled to 1000 steps inside `Knob`; `SpectrumView` draws two log-frequency curves with `QPainter`).
- [ ] **Step 4: Run tests.** Run: `QT_QPA_PLATFORM=offscreen pytest tests/test_panel.py -v`. Expected: PASS.
- [ ] **Step 5: Commit.** `git add src/audora/ui tests/test_panel.py && git commit -m "add control panel widgets"`

### Task 16: Live playback in the window

**Files:** Modify `src/audora/ui/main_window.py`, `tests/test_main_window.py`

**Interfaces:**
- Consumes: Tasks 12-15.
- Produces: `MainWindow(controller, output_factory=open_output)`; the old Preview A/B, Switch A/B and preview-file code is removed. New members: `panel: ControlPanel`; a transport bar (`play_button`, `position_slider`, `time_label`); `player: LivePlayer | None`; `play_current()`, `stop_playback()`, `audio_message: QLabel`.
  Behaviour:
  - Selecting a track and pressing Play runs `controller.prepare(index)` as a locked background job (progress shown), then opens `output_factory(sr, channels)`; if that returns `(None, msg)` the label shows `Live playback unavailable: <msg>`, Play stays disabled, and Master/Export still work.
  - Every `tweaksChanged` calls `controller.set_tweaks(index, tweaks, record=False)` and `player.set_tweaks(tweaks)` immediately. 150 ms after the last change `controller.refresh(index, tweaks, seconds=10)` runs in a worker and `player.set_tweaks(tweaks, prepared)` applies the result; 700 ms after, the same with `seconds=60`. A newer change cancels an older refresh's result (generation counter). `gestureEnded` records one history step.
  - Undo, Redo, Reset restore knobs through `panel.set_tweaks` and the player. Bypass and Gain Match call the player. A 20 Hz timer updates position, meters and spectrum. Changing the selected track, style, loudness choice or reference stops playback and discards the player (a style or target change clears `prepared`). Closing the window stops the player, joins its thread, then removes the working folder.
  - The window's existing job lock (Task 11 of the first plan) also disables the transport and panel while analysing, preparing or exporting.

- [ ] **Step 1: Write the failing tests** (offscreen, a `FakeOutput`-returning factory):
  - `test_play_prepares_then_plays`: add a 6 s track, `play_current()`, wait for the job, process events: `player.state == "playing"`.
  - `test_no_audio_device_keeps_export_working`: factory returns `(None, "No audio output device was found")`: `audio_message` shows it, `play_button` disabled, `export("wav", out_dir)` still writes the master.
  - `test_a_knob_reaches_the_player_and_the_controller`: moving the Presence knob calls `player.set_tweaks` with `presence_db` changed, and `controller.items[0].tweaks.presence_db` matches.
  - `test_undo_restores_the_knobs_and_the_sound`: drag a knob (gesture), undo: knob value back, player tweaks back.
  - `test_changing_style_stops_playback`.
  - `test_refresh_is_debounced_and_the_latest_wins`: three quick knob changes cause one applied `prepared` for the last value (spy on `controller.refresh`), and it is applied to the player within 3 s of the last change on a 6 s track.
  - `test_controls_locked_while_preparing` (as the existing lock test).
  - `test_closing_during_playback_is_clean`: subprocess script as in the earlier close test, with playing audio through `FakeOutput`: exit code 0.
  - `test_transport_seek_and_time_label`.
  - Remove the old preview tests (`test_preview_toggle_does_not_crash_without_audio`) with the preview code they covered.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement** the window changes.
- [ ] **Step 4: Run tests.** Run: `QT_QPA_PLATFORM=offscreen pytest tests/test_main_window.py -v`. Expected: PASS. Then launch the window offscreen for 3 seconds as a smoke check.
- [ ] **Step 5: Commit.** `git add src/audora/ui tests/test_main_window.py && git commit -m "add live playback to the window"`

### Task 17: Switch export, batch and command line to the stream; retire the offline stages

**Files:**
- Modify: `src/audora/chain.py`, `src/audora/audio.py` (`output_path` gains `tag`), `src/audora/batch.py`, `src/audora/ui/controller.py`, `tests/test_batch.py`, `tests/test_chain.py`, `tests/test_audio.py`
- Delete: `src/audora/dsp/saturation.py`, `src/audora/dsp/stereo.py`, `src/audora/dsp/limiter.py`, `src/audora/preview.py`, `AppController.preview_pair` and its test, `tests/test_saturation_stereo.py`, `tests/test_limiter.py`, `tests/test_highs.py` (keep only `scale_deharsh` tests, moved to `tests/test_dsp_planning.py`), `tests/test_dynamics.py` (keep `plan_compression` tests there), `tests/test_preview.py`
- Trim (keep only the planning helpers): `src/audora/dsp/dynamics.py` keeps `BandComp`, `plan_compression`, `_split`, constants; `src/audora/dsp/highs.py` keeps `scale_deharsh` and its constants; `src/audora/dsp/eq.py` keeps `EqBand`, `plan_eq`, `EQ_LIMIT_DB`.

**Interfaces:**
- Produces:
  ```python
  # chain.py: master keeps its place and gains tweaks; MasterSettings and MasterResult are unchanged
  def master(audio: Audio, settings: MasterSettings = MasterSettings(), reference: Audio | None = None,
             tweaks: Tweaks = Tweaks()) -> MasterResult      # now render_to_target
  # audio.py
  def output_path(src: Path, out_dir: Path, ext: str, tag: str = "") -> Path    # "<stem>_audora<tag>.<ext>", numbered _2, _3 on collision
  ```
  `batch.process_batch` and `controller.export` pass `tag=settings_tag(style, target, tweaks)`; the controller's `master_all` passes each track's `tweaks`; the command line gets no new flags.

- [ ] **Step 1: Update the tests first (they must fail against today's code where behaviour changes):**
  - `test_output_path_with_a_tag`: `output_path(src, folder, "wav", "_Balanced_-14LUFS").name == "ü track_audora_Balanced_-14LUFS.wav"`, collisions give `..._2.wav`.
  - In `tests/test_batch.py` and `tests/test_controller.py` change every expected name to the tagged form (for the default settings `<stem>_audora_Balanced_-14LUFS.wav`); the CLI success test expects the tagged name.
  - `test_export_name_marks_custom_tweaks`: a track with `presence_db=2` exports as `..._audora_Balanced_-14LUFS_custom.wav`.
  - `test_master_with_tweaks_matches_render_to_target`: `master(x, settings, tweaks=t).audio` equals `render_to_target(...).audio`.
  - `test_export_of_a_four_minute_song_is_fast`: `master(fake_song(240))` finishes in under 30 s.
  - All of `tests/test_chain.py` and `tests/test_reference.py` stay as they are and must still pass on the stream-based `master`. If a threshold test fails because of a legitimate behaviour change (the compression fix, the new saturation), rule on it in the ledger, adjusting only that threshold.
- [ ] **Step 2: Run to verify failure.** Run: `QT_QPA_PLATFORM=offscreen pytest -q`. Expected: the renamed-output and tweaks tests FAIL.
- [ ] **Step 3: Implement.** Reimplement `master` on `render_to_target`; add `tag` to `output_path`; thread the tag and tweaks through batch and controller; delete the offline stage modules and their tests; keep the planning helpers.
- [ ] **Step 4: Run tests.** Run: `QT_QPA_PLATFORM=offscreen pytest -q`. Expected: all pass. Run `grep -rn "limit_true_peak\|adjust_stereo\|tame_highs\|saturate(\|multiband_compress\|apply_bands" src` and expect no matches.
- [ ] **Step 5: Commit.** `git add -A src tests && git commit -m "run export, batch and CLI on the stream; remove offline stages"`

### Task 18: Packaging, documentation and the Windows build

**Files:** Modify `.github/workflows/build-windows.yml`, `src/audora/selftest.py`, `README.md`, `pyproject.toml`; Create `tests/test_selftest_stream.py`

**Interfaces:**
- Produces: the self-test additionally renders a 3-second built-in signal through `StreamChain`, reports `audio output: available` or `audio output: unavailable (<message>)` (informational, never a failure), and checks that the audio-output library imports without crashing the app; the PyInstaller command gains `--collect-all sounddevice`; the README documents the control panel, live playback, the no-audio-device message, the new export names, and that knob ranges are starting values.

- [ ] **Step 1: Write the failing test** `test_selftest_reports_the_stream_and_audio_output`: `run_selftest()` returns 0, its report contains `stream render` and `audio output`, and a monkeypatched failing `open_output` still returns 0.
- [ ] **Step 2: Run to verify failure.** Expected: FAIL.
- [ ] **Step 3: Implement** the self-test additions, the workflow flag, and the README changes.
- [ ] **Step 4: Run the full suite.** Run: `QT_QPA_PLATFORM=offscreen pytest -q`. Expected: all pass. Build a Linux package with PyInstaller (same flags as the workflow) and run `AUDORA --selftest`; expect `RESULT: PASS`.
- [ ] **Step 5: Commit, push, update the pull request, and confirm the Windows build.** `git add -A && git commit -m "package live controls and update docs"`; `git push -u origin audora-manual-controls`; open a pull request into `audora-implementation` (or `main` if pull request 1 has merged) with the deferred items and rulings; wait for the "Build AUDORA for Windows" check; it must pass, including the self-test of the built `.exe`. Confirm the `AUDORA-windows` artifact exists. The runner has no sound card, so live audio is verified only on the owner's PC.

---

## Handoff to the owner

After Task 18 the owner runs the Windows build on their own PC with speakers: play a song, move each knob while it plays, and listen for clicks, dropouts or loudness jumps. If playback crackles, raise `LIVE_BUFFER_MS` (one constant in `play/player.py`). Knob ranges, filter frequencies and the style values are starting points to tune by ear; each lives in one named place (`KNOB_RANGES`, `params_for`, `STYLES`).
