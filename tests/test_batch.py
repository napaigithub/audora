from pathlib import Path

import pytest

from audora import __main__ as entry
from audora.audio import load_audio, mp3_supported, save_wav
from audora.batch import BatchItem, process_batch
from audora.chain import MasterSettings
from audora.cli import main
from signals import fake_song


def _song(path: Path, seed: int = 0, sr: int = 44100) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_wav(fake_song(3.0, sr=sr, seed=seed), path)
    return path


def test_batch_one_output_per_input(tmp_path):
    srcs = [_song(tmp_path / "in" / f"{n}.wav", seed=i) for i, n in enumerate("abc")]
    items = process_batch(srcs, tmp_path / "out", MasterSettings())
    assert [i.output.name for i in items] == ["a_audora_Balanced_-14LUFS.wav", "b_audora_Balanced_-14LUFS.wav", "c_audora_Balanced_-14LUFS.wav"]
    assert all(isinstance(i, BatchItem) and i.error is None and i.result is not None for i in items)
    assert all(load_audio(i.output).sr == 44100 for i in items)


def test_bad_file_does_not_stop_batch(tmp_path):
    good1 = _song(tmp_path / "a.wav")
    bad = tmp_path / "b.wav"
    bad.write_text("not audio")
    good2 = _song(tmp_path / "c.wav", seed=2)
    items = process_batch([good1, bad, good2], tmp_path / "out", MasterSettings())
    assert items[0].error is None and items[2].error is None
    assert items[1].error and "b.wav" in items[1].error and items[1].output is None
    assert not list((tmp_path / "out").glob("b_*"))


def test_missing_file_is_an_error_item(tmp_path):
    items = process_batch([tmp_path / "ghost.wav"], tmp_path / "out", MasterSettings())
    assert items[0].error and items[0].output is None


def test_too_short_file_is_an_error_item(tmp_path):
    short = tmp_path / "short.wav"
    save_wav(fake_song(3.0).replace(fake_song(3.0).samples[:22050]), short)      # 0.5 s
    items = process_batch([short], tmp_path / "out", MasterSettings())
    assert "too short or silent" in items[0].error


def test_unicode_and_spaces_in_name(tmp_path):
    src = _song(tmp_path / "my songs" / "mi canción ñ.wav")
    items = process_batch([src], tmp_path / "out dir", MasterSettings())
    assert items[0].error is None
    assert items[0].output.name == "mi canción ñ_audora_Balanced_-14LUFS.wav" and items[0].output.exists()


def test_never_overwrites_source_or_prior_output(tmp_path):
    src = _song(tmp_path / "a.wav")
    before = src.read_bytes()
    first = process_batch([src], tmp_path, MasterSettings())[0]
    second = process_batch([src], tmp_path, MasterSettings())[0]
    assert (first.output.name, second.output.name) == ("a_audora_Balanced_-14LUFS.wav", "a_audora_Balanced_-14LUFS_2.wav")
    assert src.read_bytes() == before


def test_progress_called_per_file(tmp_path):
    srcs = [_song(tmp_path / f"{n}.wav", seed=i) for i, n in enumerate("abc")]
    calls = []
    process_batch(srcs, tmp_path / "out", MasterSettings(), progress=lambda done, total: calls.append((done, total)))
    assert calls == [(1, 3), (2, 3), (3, 3)]


def test_unknown_format_rejected_up_front(tmp_path):
    with pytest.raises(ValueError):
        process_batch([_song(tmp_path / "a.wav")], tmp_path / "out", MasterSettings(), fmt="ogg")


@pytest.mark.skipif(not mp3_supported(), reason="no MP3 encoder available")
def test_mp3_output(tmp_path):
    items = process_batch([_song(tmp_path / "a.wav")], tmp_path / "out", MasterSettings(), fmt="mp3")
    assert items[0].output.suffix == ".mp3" and load_audio(items[0].output).sr == 44100


def test_cli_success_creates_output(tmp_path, capsys):
    src = _song(tmp_path / "a.wav")
    code = main(["master", str(src), "--out", str(tmp_path / "out"), "--style", "open", "--target", "loud"])
    assert code == 0
    assert (tmp_path / "out" / "a_audora_Open_-9LUFS.wav").exists()          # --style open --target loud
    assert "a.wav" in capsys.readouterr().out


def test_cli_returns_nonzero_on_failure(tmp_path, capsys):
    bad = tmp_path / "bad.wav"
    bad.write_text("nope")
    code = main(["master", str(bad), "--out", str(tmp_path / "out")])
    captured = capsys.readouterr()
    assert code != 0
    assert "bad.wav" in captured.out + captured.err


def test_cli_rejects_unknown_target(tmp_path):
    src = _song(tmp_path / "a.wav")
    with pytest.raises(SystemExit):
        main(["master", str(src), "--target", "ultra"])


def test_module_entry_dispatches_to_cli(tmp_path):
    src = _song(tmp_path / "a.wav")
    assert entry.main(["master", str(src), "--out", str(tmp_path / "out")]) == 0
