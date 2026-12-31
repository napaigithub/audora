import json

import pytest

from audora.presets import Preset, list_presets, load_preset, save_preset
from audora.stream.tweaks import Tweaks


def test_a_saved_preset_comes_back_as_it_was(tmp_path):
    t = Tweaks(eq_low_db=2.0, presence_db=1.5, stereo_pct=30.0, loudness_lufs=None)
    path = save_preset("My warm", "warm", -11.0, t, tmp_path)
    assert load_preset(path) == Preset("My warm", "warm", -11.0, t)


def test_presets_are_listed_by_name_and_resaving_replaces(tmp_path):
    save_preset("zeta", "open", -14.0, Tweaks(), tmp_path)
    save_preset("Alpha", "warm", -14.0, Tweaks(), tmp_path)
    save_preset("zeta", "warm", -9.0, Tweaks(), tmp_path)
    found = list_presets(tmp_path)
    assert [name for name, _ in found] == ["Alpha", "zeta"]
    assert load_preset(found[1][1]).target_lufs == -9.0


def test_a_name_with_path_characters_stays_inside_the_folder(tmp_path):
    path = save_preset(r"..\..//evil:name?", "warm", -14.0, Tweaks(), tmp_path)
    assert path.parent == tmp_path and load_preset(path).name == r"..\..//evil:name?"


def test_an_empty_name_is_refused(tmp_path):
    with pytest.raises(ValueError):
        save_preset("   ", "warm", -14.0, Tweaks(), tmp_path)


def test_damaged_files_are_skipped_in_the_list_and_refused_on_load(tmp_path):
    (tmp_path / "broken.json").write_text("{nope")
    (tmp_path / "wrong.json").write_text(json.dumps({"name": "x", "style": "loud-pink", "target_lufs": -14}))
    save_preset("good", "open", -14.0, Tweaks(), tmp_path)
    assert [name for name, _ in list_presets(tmp_path)] == ["good"]
    with pytest.raises(ValueError):
        load_preset(tmp_path / "wrong.json")


def test_out_of_range_knobs_in_a_hand_edited_file_are_clamped(tmp_path):
    path = save_preset("p", "open", -14.0, Tweaks(), tmp_path)
    data = json.loads(path.read_text())
    data["tweaks"]["eq_low_db"] = 999
    data["tweaks"]["future_knob"] = 1
    path.write_text(json.dumps(data))
    assert load_preset(path).tweaks.eq_low_db == 6.0


def test_a_missing_folder_lists_nothing(tmp_path):
    assert list_presets(tmp_path / "nope") == []


def test_there_is_a_ready_made_preset_for_each_genre():
    from audora.presets import GENRE_PRESETS
    from audora.styles import STYLES

    names = [p.name for p in GENRE_PRESETS]
    assert names == ["Pop", "Rock", "Hip-hop / Trap", "EDM", "R&B", "Country", "Acoustic", "Lo-fi"]
    for p in GENRE_PRESETS:
        assert p.style in STYLES and p.target_lufs in (-14.0, -11.0, -9.0), p.name
        assert p.tweaks == p.tweaks.clamped() and p.tweaks.loudness_lufs is None, p.name
        assert not p.tweaks.is_default, p.name
    assert len({(p.style, p.target_lufs, p.tweaks) for p in GENRE_PRESETS}) == len(GENRE_PRESETS)
