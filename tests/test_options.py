# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""Unusable option values are refused; small input cases of the library."""
import sys
import wave

import pytest

from amv_stt.audio.loader import get_audio_info
from amv_stt.audio.preprocessor import ensure_wav_format, preprocess
from amv_stt.cli import main as cli
from amv_stt.cli.diarize import format_timestamp
from amv_stt.export.result import Segment, TranscriptResult
from amv_stt.export.vtt import to_vtt


@pytest.mark.parametrize("argv", [
    ["transcribe", "a.wav", "--threads", "0"],
    ["transcribe", "a.wav", "--threads=-1"],
    ["transcribe", "a.wav", "--beam-size=-3"],
    ["transcribe", "a.wav", "--temperature", "nan"],
    ["transcribe", "a.wav", "--temperature=-0.1"],
    ["diarize", "a.wav", "--speakers", "0"],
    ["diarize", "a.wav", "--window-shift-ratio", "nan"],
    ["diarize", "a.wav", "--window-shift-ratio", "2"],
    ["listen", "--speakers=-1"],
    ["listen", "--duration=-5"],
    ["live", "--chunk-sec", "0"],
    ["live", "--chunk-sec", "inf"],
    ["app", "--port", "65536"],
    ["web", "--port=-1"],
    ["app", "--speakers", "x"],
])
def test_unusable_values_are_refused_with_a_message(monkeypatch, capsys, argv):
    for name in [n for n in vars(cli) if n.startswith("run_")]:
        monkeypatch.setattr(cli, name, lambda args: pytest.fail("accepted"))
    monkeypatch.setattr(sys, "argv", ["amv-stt", *argv])
    with pytest.raises(SystemExit) as info:
        cli._run_cli()
    assert info.value.code == 2 and "is not a" in capsys.readouterr().err


def test_times_never_show_60_seconds():
    result = TranscriptResult("x", [Segment(59.9999, 3599.9999, "x")])
    assert "00:01:00,000 --> 01:00:00,000" in result.to_srt()
    assert "00:01:00.000 --> 01:00:00.000" in result.to_vtt()
    assert "00:01:00.000 --> 01:00:00.000" in to_vtt(result)
    assert format_timestamp(59.999) == "01:00.00"


def test_the_library_takes_path_objects(tmp_path):
    audio = tmp_path / "a.wav"
    with wave.open(str(audio), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\0\0" * 16000)
    assert ensure_wav_format(audio) == str(audio)
    assert preprocess(audio) == str(audio)
    assert get_audio_info(audio)["format"]["duration"] == 1.0
