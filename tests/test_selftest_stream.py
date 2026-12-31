import audora.selftest as selftest


def test_selftest_reports_the_stream_and_audio_output(capsys):
    assert selftest.run_selftest() == 0
    report = capsys.readouterr().out
    assert "stream render" in report and "audio output" in report


def test_selftest_still_passes_when_audio_output_is_unavailable(monkeypatch, capsys):
    import audora.play.output as output
    monkeypatch.setattr(output, "open_output", lambda *a, **k: (None, "no sound device"))
    assert selftest.run_selftest() == 0
    assert "audio output: unavailable (no sound device)" in capsys.readouterr().out


def test_selftest_still_passes_when_opening_audio_output_raises(monkeypatch, capsys):
    import audora.play.output as output

    def boom(*a, **k):
        raise OSError("driver exploded")

    monkeypatch.setattr(output, "open_output", boom)
    assert selftest.run_selftest() == 0
    assert "unavailable" in capsys.readouterr().out


def test_the_app_logo_ships_with_the_package():
    from audora.assets import logo_path
    p = logo_path()
    assert p.exists() and p.suffix == ".png"
