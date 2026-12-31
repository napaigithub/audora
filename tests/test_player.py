import math
import threading
import time

import numpy as np
import pytest

from audora.chain import MasterSettings
from audora.loudness import integrated_lufs
from audora.audio import Audio
from audora.play.output import FakeOutput
from audora.play.player import LIVE_BUFFER_MS, LivePlayer, MeterReading
from audora.play.ring import RingBuffer
from audora.stream.chain import StreamChain, render_chain
from audora.stream.render import prepare_track
from audora.stream.tweaks import Tweaks
from signals import fake_song, pink_noise


def _rms(a):
    return math.sqrt(float(np.mean(np.asarray(a, dtype=np.float64) ** 2)))


def _band_db(a, sr, lo, hi):
    spec = np.abs(np.fft.rfft(a[:, 0].astype(np.float64))) ** 2
    f = np.fft.rfftfreq(len(a), 1 / sr)
    return 10 * math.log10(spec[(f > lo) & (f < hi)].sum())


def read(player, out, seconds, chunk=1024, timeout=10.0):
    """Pull `seconds` of audio the way a sound card would, but only when the render thread has it ready."""
    total, chunks, got = int(seconds * out.sr), [], 0
    while got < total:
        n = min(chunk, total - got)
        t0 = time.time()
        while player.buffered_frames < n and player.state == "playing":
            time.sleep(0.002)
            assert time.time() - t0 < timeout, "the render thread did not keep up"
        chunks.append(out.read(n))
        got += n
    return np.vstack(chunks)


@pytest.fixture(scope="module")
def song():
    audio = fake_song(10.0, seed=11)
    return audio, prepare_track(audio, MasterSettings())


@pytest.fixture
def rig(song):
    audio, prepared = song
    out = FakeOutput(audio.sr, audio.channels)
    player = LivePlayer(audio, prepared, out)
    yield player, out, audio, prepared
    player.close()


def test_ring_buffer_round_trip_and_underrun():
    ring = RingBuffer(2, 1000)
    x = np.arange(600, dtype=np.float32).reshape(300, 2)
    assert ring.write(x) == 300 and ring.available == 300 and ring.free == 700
    assert np.array_equal(ring.read(100), x[:100]) and np.array_equal(ring.read(200), x[100:])
    assert ring.read(1) is None
    ring.write(x)
    ring.clear()
    assert ring.available == 0
    big = np.zeros((1500, 2), dtype=np.float32)
    assert ring.write(big) == 1000                       # only what fits is accepted
    wrapped = np.arange(1200, dtype=np.float32).reshape(600, 2)
    ring.clear(); ring.write(wrapped); ring.read(450); ring.write(wrapped[:300])
    assert np.array_equal(ring.read(450), np.vstack([wrapped[450:], wrapped[:300]]))


def test_plays_exactly_what_the_chain_renders(rig):
    player, out, audio, prepared = rig
    expected = render_chain(StreamChain(prepared.plan, prepared.tweaks, prepared.gain_db, prepared.makeups_db), audio)
    player.play()
    played = read(player, out, 5.0)
    assert played.shape == (5 * audio.sr, 2) and player.underruns == 0
    assert np.max(np.abs(played - expected.samples[:len(played)])) < 1e-5


def test_pause_stops_and_play_resumes(rig):
    player, out, audio, prepared = rig
    player.play()
    read(player, out, 1.0)
    player.pause()
    at = player.position_s
    assert player.state == "paused" and np.all(out.read(2048) == 0)
    assert player.position_s == at
    player.play()
    assert player.state == "playing" and abs(player.position_s - at) < 0.01
    after = read(player, out, 0.5)
    assert np.any(after != 0)


def test_seek_lands_in_the_right_place(rig):
    player, out, audio, prepared = rig
    expected = render_chain(StreamChain(prepared.plan, prepared.tweaks, prepared.gain_db, prepared.makeups_db), audio)
    player.play()
    read(player, out, 0.5)
    player.seek(3.0)
    assert abs(player.position_s - 3.0) < 0.05
    got = read(player, out, 2.0)
    start = int(3.0 * audio.sr)
    ref = expected.samples[start:start + len(got)]
    settled = slice(int(0.5 * audio.sr), None)
    assert _rms(got[settled] - ref[settled]) < 0.1 * _rms(ref[settled])


def test_edges_clamp_and_end_cleanly(song):
    audio, prepared = song
    short = Audio(audio.samples[:int(1.2 * audio.sr)], audio.sr)
    out = FakeOutput(short.sr, short.channels)
    player = LivePlayer(short, prepare_track(short, MasterSettings()), out)
    try:
        player.seek(-5.0)
        assert player.position_s == 0.0
        player.play()
        read(player, out, 1.0)
        deadline = time.time() + 5
        while player.state != "ended" and time.time() < deadline:
            out.read(1024)
            time.sleep(0.005)
        assert player.state == "ended" and np.all(out.read(1024) == 0)
        player.play()                                      # play at the end restarts from the beginning
        assert player.state == "playing" and player.position_s < 0.1
        player.seek(1e9)
        assert player.state == "ended" and abs(player.position_s - short.duration_s) < 0.01
        assert np.all(out.read(1024) == 0)
    finally:
        player.close()


def test_a_knob_is_heard_within_a_quarter_second():
    sr = 44100
    noise = pink_noise(12.0, dbfs=-20.0, seed=31)
    prepared = prepare_track(noise, MasterSettings())
    out = FakeOutput(sr, 2)
    player = LivePlayer(noise, prepared, out)
    try:
        player.play()
        before = read(player, out, 1.0)
        player.set_tweaks(Tweaks(eq_high_db=6.0))
        heard = []
        for _ in range(int(0.30 * sr) // 441):
            heard.append(read(player, out, 0.01, chunk=441))
        after = read(player, out, 1.0)
        window = np.vstack(heard)
        # a +6 dB shelf is partly countered by the compressor, so the settled change is about +3 dB
        assert _band_db(after[-sr // 2:], sr, 6000, 14000) - _band_db(before[-sr // 2:], sr, 6000, 14000) >= 2.5
        # the change is already there in the last 0.1 s of the 0.3 s window after the knob call
        assert _band_db(window[-int(0.1 * sr):], sr, 6000, 14000) - _band_db(before[-int(0.1 * sr):], sr, 6000, 14000) >= 1.5
        assert LIVE_BUFFER_MS <= 250
    finally:
        player.close()


def test_bypass_plays_the_original_and_gain_match_levels_it(rig):
    player, out, audio, prepared = rig
    player.play()
    read(player, out, 1.0)
    player.set_bypass(True)
    read(player, out, 0.3)                                  # let the 20 ms crossfade and the buffer pass
    start = int(round(player.position_s * audio.sr))
    got = read(player, out, 0.5)
    assert np.max(np.abs(got - audio.samples[start:start + len(got)])) < 1e-4
    player.set_gain_match(True)
    read(player, out, 0.3)
    matched = read(player, out, 3.0)
    assert abs(integrated_lufs(Audio(matched, audio.sr)) - prepared.plan.target_lufs) < 1.0
    player.set_bypass(False)
    player.set_gain_match(False)


def test_no_dropouts_while_the_window_is_busy(rig):
    """A window doing Python work half of the time (10 ms periods) must not starve the sound card."""
    player, out, audio, prepared = rig
    stop = threading.Event()

    def busy_window():
        while not stop.is_set():
            t = time.perf_counter()
            while time.perf_counter() - t < 0.005:
                sum(i * i for i in range(200))
            time.sleep(0.005)

    worker = threading.Thread(target=busy_window, daemon=True)
    worker.start()
    try:
        player.play()
        time.sleep(0.4)                                     # the first buffer fills
        t_end, pulled, t0 = time.time() + 3.0, 0, time.time()
        while time.time() < t_end:
            want = int((time.time() - t0) * audio.sr) - pulled
            if want >= 220:
                out.read(want)
                pulled += want
            time.sleep(0.005)
        assert player.underruns == 0
    finally:
        stop.set()


def test_close_stops_the_thread_and_is_idempotent(song):
    audio, prepared = song
    out = FakeOutput(audio.sr, audio.channels)
    before = {t.name for t in threading.enumerate()}
    player = LivePlayer(audio, prepared, out)
    player.play()
    time.sleep(0.1)
    player.close()
    player.close()
    deadline = time.time() + 1.0
    while time.time() < deadline and any(t.name.startswith("audora-render") for t in threading.enumerate()):
        time.sleep(0.01)
    assert not any(t.name.startswith("audora-render") for t in threading.enumerate())


def test_meters_report_levels_and_spectra(rig):
    player, out, audio, prepared = rig
    player.play()
    read(player, out, 4.0)
    m = player.meters()
    assert isinstance(m, MeterReading)
    assert np.isfinite(m.momentary_lufs) and abs(m.momentary_lufs - prepared.plan.target_lufs) < 6.0
    assert np.isfinite(m.short_term_lufs) and m.true_peak_dbtp <= -0.9 and m.gain_reduction_db >= 0.0
    assert len(m.spectrum_master[0]) == 96 and len(m.spectrum_original[1]) == 96


@pytest.mark.parametrize("channels,sr", [(1, 44100), (2, 32000)])
def test_mono_and_other_sample_rates_play(channels, sr):
    audio = fake_song(6.0, sr=sr, seed=12)
    if channels == 1:
        audio = audio.replace(audio.samples[:, :1])
    out = FakeOutput(sr, channels)
    player = LivePlayer(audio, prepare_track(audio, MasterSettings()), out)
    try:
        player.play()
        got = read(player, out, 2.0)
        assert got.shape == (2 * sr, channels) and np.isfinite(got).all() and np.any(got != 0)
    finally:
        player.close()


def test_play_after_seeking_away_from_the_end_continues_from_there(rig):
    """Review finding: after the song ended, seek(5) left the state at 'ended' and play() restarted from 0."""
    player, out, audio, prepared = rig
    player.seek(player.duration_s)
    assert player.state == "ended"
    player.seek(5.0)
    assert player.state != "ended"
    player.play()
    assert abs(player.position_s - 5.0) < 0.05


def test_a_seek_that_arrives_while_another_is_being_applied_wins(rig):
    """Review finding: the render thread read the epoch after releasing the lock that handed it the seek, so a
    second seek in between left it playing the first target while reporting the second position."""
    player, out, audio, prepared = rig
    expected = render_chain(StreamChain(prepared.plan, prepared.tweaks, prepared.gain_db, prepared.makeups_db), audio)
    real_reset, fired = player._chain.reset, []

    def reset_then_seek_again():
        real_reset()
        if not fired:
            fired.append(1)
            player.seek(5.0)                                   # lands exactly while the first seek is being applied
    player._chain.reset = reset_then_seek_again
    player.seek(0.0)
    player.play()
    got = read(player, out, 1.5)
    assert fired
    start = int(5.0 * audio.sr)
    ref = expected.samples[start:start + len(got)]
    settled = slice(int(0.5 * audio.sr), None)
    assert _rms(got[settled] - ref[settled]) < 0.1 * _rms(ref[settled])


def test_a_loudness_move_is_heard_at_once_without_waiting_for_the_recalculation(rig):
    """Found with the owner's 4-minute song: the Loudness knob did nothing until a background recalculation
    finished, many seconds later."""
    player, out, audio, prepared = rig
    other = FakeOutput(audio.sr, audio.channels)
    unchanged = LivePlayer(audio, prepared, other)
    try:
        for p in (player, unchanged):
            p.play()
        read(player, out, 0.5), read(unchanged, other, 0.5)
        player.set_tweaks(Tweaks(loudness_lufs=-20.0))                  # no `prepared`: nothing recalculated yet
        got, ref = read(player, out, 2.0), read(unchanged, other, 2.0)
        half = int(0.5 * audio.sr)
        assert 20 * np.log10(_rms(got[half:]) / _rms(ref[half:])) == pytest.approx(-6.0, abs=1.0)
    finally:
        unchanged.close()
