import dataclasses

import audora.selftest as selftest
from audora.__main__ import main


def test_selftest_exits_zero():
    assert main(["--selftest"]) == 0


def test_selftest_fails_when_the_target_is_missed(monkeypatch):
    real_master = selftest.master

    def broken(audio, settings):
        result = real_master(audio, settings)
        return dataclasses.replace(result, after=dataclasses.replace(result.after, loudness_lufs=-5.0))

    monkeypatch.setattr(selftest, "master", broken)
    assert selftest.run_selftest() == 1


def test_selftest_fails_when_the_ceiling_is_broken(monkeypatch):
    real_master = selftest.master

    def broken(audio, settings):
        result = real_master(audio, settings)
        return dataclasses.replace(result, after=dataclasses.replace(result.after, true_peak_dbtp=0.5))

    monkeypatch.setattr(selftest, "master", broken)
    assert selftest.run_selftest() == 1


def test_selftest_writes_a_report_when_asked(monkeypatch, tmp_path):
    log = tmp_path / "report.txt"
    monkeypatch.setenv("AUDORA_SELFTEST_LOG", str(log))
    assert selftest.run_selftest() == 0
    text = log.read_text()
    assert "AUDORA selftest" in text and "PASS" in text
