# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""A failure does not look like success, and stdout holds only the result."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from amv_stt.audio import preprocessor
from amv_stt.cli import demo, main as cli, transcribe
from amv_stt.export.result import TranscriptResult
from amv_stt.models.hub import ModelHub
from amv_stt.platform import installer


def run(monkeypatch, *argv):
    """The exit status of `amv-stt ...`."""
    monkeypatch.setattr(sys, "argv", ["amv-stt", *argv])
    try:
        return cli.main() or 0
    except SystemExit as exc:
        return exc.code or 0


@pytest.mark.parametrize("results,status", [
    ({"whisper": False, "model(tiny)": False}, 1),
    ({"ffmpeg": False, "whisper": True}, 1),
    ({"whisper": True, "model(tiny)": True}, 0),
])
def test_install_reports_failed_components(monkeypatch, capsys, results, status):
    monkeypatch.setattr(installer.EngineInstaller, "install_standard", classmethod(lambda cls: results))
    assert run(monkeypatch, "install") == status
    captured = capsys.readouterr()
    assert ("Setup complete" in captured.out) == (status == 0)
    assert ("Setup incomplete" in captured.err) == (status == 1)


@pytest.mark.parametrize("module,expected", [(None, False), (object(), True)])
def test_diarization_needs_something_that_runs_the_models(monkeypatch, module, expected):
    monkeypatch.setattr(installer.EngineInstaller, "install_sherpa_onnx", classmethod(lambda cls, **kw: False))
    monkeypatch.setattr(ModelHub, "ensure_model", classmethod(lambda cls, *a: "model"))
    monkeypatch.setattr(installer.importlib.util, "find_spec", lambda name: module)
    assert installer.EngineInstaller.install_diarization() is expected


@pytest.fixture
def engine(monkeypatch, tmp_path):
    """`transcribe` with an engine that returns the given text."""
    state = SimpleNamespace(text="hello", audio=str(tmp_path / "a.wav"))
    Path(state.audio).write_bytes(b"RIFF")

    monkeypatch.setattr(ModelHub, "ensure_model_interactive", classmethod(lambda cls, *a: True))
    monkeypatch.setattr(transcribe, "create_engine", lambda **kw: SimpleNamespace(
        transcribe=lambda path, **k: TranscriptResult(state.text, []), get_info=dict))
    return state


@pytest.mark.parametrize("text,noted", [("hello", False), ("", True)])
def test_an_empty_transcript_is_noted_on_stderr(engine, monkeypatch, capsys, text, noted):
    engine.text = text
    assert run(monkeypatch, "transcribe", engine.audio, "--format", "json", "--verbose") == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["text"] == text
    assert ("No speech was recognized" in captured.err) is noted


def test_demo_prints_only_the_result_on_stdout(engine, monkeypatch, capsys):
    monkeypatch.setattr(demo, "ensure_demo_audio", lambda: engine.audio)
    assert run(monkeypatch, "demo", "--format", "json") == 0
    assert json.loads(capsys.readouterr().out)["text"] == "hello"


def test_a_missing_audio_file_is_named_before_any_download(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(ModelHub, "ensure_model_interactive", classmethod(lambda cls, *a: pytest.fail("download")))
    assert run(monkeypatch, "transcribe", str(tmp_path / "no.wav")) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "Input audio file not found" in captured.err


@pytest.mark.parametrize("error,shown", [
    (FileNotFoundError("Cannot locate 'whisper.cpp'. Run: amv-stt install"), "Run: amv-stt install"),
    (FileNotFoundError(2, "No such file", "whisper-cli"), "No such file or program: 'whisper-cli'"),
])
def test_a_missing_program_is_not_reported_as_missing_audio(monkeypatch, capsys, error, shown):
    def fail(args):
        raise error

    monkeypatch.setattr(cli, "run_transcribe", fail)
    assert run(monkeypatch, "transcribe", "a.wav") == 1
    captured = capsys.readouterr()
    assert shown in captured.err and "Input audio" not in captured.err and captured.out == ""


def test_missing_ffmpeg_is_named_and_leaves_no_temporary_file(monkeypatch, tmp_path):
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"x" * 100)
    temp = tmp_path / "tmp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    monkeypatch.setenv("PATH", str(temp))
    with pytest.raises(FileNotFoundError, match="pkg install ffmpeg"):
        preprocessor.preprocess(str(audio))
    assert list(temp.iterdir()) == []


def test_benchmark_of_a_missing_file_fails(monkeypatch, capsys, tmp_path):
    assert run(monkeypatch, "benchmark", "--audio", str(tmp_path / "no.wav")) == 1
    assert "not found" in capsys.readouterr().err


def test_ctrl_c_exits_130(monkeypatch):
    def interrupt(args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_transcribe", interrupt)
    assert run(monkeypatch, "transcribe", "a.wav") == 130


def test_the_module_the_node_package_runs_passes_the_exit_status_on(tmp_path):
    code = ("import runpy, sys\nfrom amv_stt.exceptions import RuntimeRequiredError\nimport amv_stt.cli.doctor as d\n"
            "def need(args): raise RuntimeRequiredError('needs runtime')\nd.run_doctor = need\n"
            "sys.argv = ['x', 'doctor']\nrunpy.run_module('amv_stt.cli.main', run_name='__main__')\n")
    root = str(Path(__file__).resolve().parents[1])
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, env={**os.environ, "PYTHONPATH": root})
    assert done.returncode == 69, done.stderr
