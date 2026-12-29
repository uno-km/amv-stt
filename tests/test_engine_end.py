# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""Engines that hang or fail, and the choice of the device."""
import logging
import sys
import time
import types
import wave

import pytest

from amv_stt import create_engine, hardware
from amv_stt.diarization.online_diarizer import OnlineSpeakerDiarizer
from amv_stt.platform import process_pool


def wav(path, seconds):
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(16000)
        file.writeframes(bytes(int(32000 * seconds)))
    return str(path)


def test_a_hanging_engine_is_ended_once():
    start = time.time()
    result = process_pool.run_isolated([sys.executable, "-c", "import time; time.sleep(60)"], timeout=1)
    assert result.returncode != 0 and "within 1 seconds" in result.stderr and "AMV_STT_TIMEOUT" in result.stderr
    assert time.time() - start < 15


def test_time_limit_follows_the_audio(tmp_path, monkeypatch):
    monkeypatch.delenv("AMV_STT_TIMEOUT", raising=False)
    assert process_pool.time_limit(wav(tmp_path / "a.wav", 2)) == 600
    assert process_pool.time_limit(wav(tmp_path / "b.wav", 30)) == 1800
    assert process_pool.time_limit(str(tmp_path / "missing.wav")) == 600
    monkeypatch.setenv("AMV_STT_TIMEOUT", "5")
    assert process_pool.time_limit("x") == 5
    monkeypatch.setenv("AMV_STT_TIMEOUT", "0")
    assert process_pool.time_limit("x") is None
    for value in ("soon", "-1", "nan"):
        monkeypatch.setenv("AMV_STT_TIMEOUT", value)
        with pytest.raises(ValueError, match="AMV_STT_TIMEOUT"):
            process_pool.time_limit("x")


@pytest.fixture
def runtime(monkeypatch):
    """A simulated amv-runtime for a phone with the named GPU family."""
    def use(family):
        profile = types.SimpleNamespace(gpu_family=family)
        core, router, vulkan = (types.ModuleType("ameva_runtime." + name) for name in ("core", "router", "vulkan"))
        core.get_runtime = lambda: types.SimpleNamespace(profile=profile)
        router.SmartRouter = lambda profile=None: types.SimpleNamespace(profile=profile)
        vulkan.get_or_create_context = lambda name: types.SimpleNamespace(backend_type="vulkan")
        package = types.ModuleType("ameva_runtime")
        package.core, package.router, package.vulkan = core, router, vulkan
        for module in (package, core, router, vulkan):
            monkeypatch.setitem(sys.modules, module.__name__, module)
    return use


def test_auto_uses_the_cpu_on_mali_and_says_so(runtime, capsys):
    runtime("Mali")
    assert hardware.resolve_device("auto")[0] == "cpu"
    assert create_engine("whisper", device="auto").device == "cpu"
    message = capsys.readouterr().err
    assert message.count("Mali") == 2 and "pip install" not in message
    assert create_engine("whisper", device="vulkan").device == "vulkan"
    assert capsys.readouterr().err == ""


def test_auto_uses_the_gpu_elsewhere(runtime):
    runtime("adreno")
    assert hardware.resolve_device("auto")[0] == "vulkan"
    assert create_engine("whisper", device="auto").device == "auto"


def test_the_command_line_program_gets_the_audio_after_a_failure(tmp_path, monkeypatch, caplog):
    engine = create_engine("sherpa", device="cpu")
    temporary = wav(tmp_path / "temporary.wav", 1)
    monkeypatch.setattr("amv_stt.audio.preprocessor.preprocess", lambda *a, **k: temporary)
    monkeypatch.setattr("amv_stt.models.hub.ModelHub.ensure_model", classmethod(lambda cls, *a, **k: str(tmp_path)))
    monkeypatch.setattr(engine, "_get_recognizer", lambda: object())  # has no create_stream
    monkeypatch.setattr(engine, "_find_binary", lambda: "sherpa")
    monkeypatch.setattr(engine, "_build_transcribe_cmd", lambda binary, folder, path: [binary, path])

    def run(cmd, timeout=None, **kw):
        with wave.open(cmd[1]) as file:  # still there
            assert file.getnframes() == 16000 and timeout == 600
        return process_pool.SubprocessResult(0, "hello", "", 0.1)

    monkeypatch.setattr(process_pool, "run_isolated", run)
    with caplog.at_level(logging.WARNING):
        assert engine.transcribe(str(tmp_path / "user.mp3")).text == "hello"
    assert "command line program" in caplog.text and not (tmp_path / "temporary.wav").exists()


def test_the_simple_speaker_method_is_not_silent(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "sherpa_onnx", None)
    with caplog.at_level(logging.WARNING):
        diarizer = OnlineSpeakerDiarizer()
    assert "less accurate" in caplog.text
    diarizer._extractor = object()  # a speaker model that fails
    assert diarizer.process_chunk(b"\x00\x40" * 16000, 0.0, 1.0).speaker == "Speaker_Unknown"


def test_an_engine_for_a_newer_cpu_is_named_with_the_way_out(tmp_path, monkeypatch):
    program = tmp_path / "whisper-cli"
    program.write_bytes(b"x")
    monkeypatch.setenv("AMV_STT_WHISPER_BIN", str(program))
    monkeypatch.setattr("amv_stt.audio.preprocessor.preprocess", lambda *a, **k: wav(tmp_path / "t.wav", 1))
    monkeypatch.setattr("amv_stt.models.hub.ModelHub.ensure_model", classmethod(lambda cls, *a, **k: str(program)))
    asked = []
    monkeypatch.setattr(process_pool, "run_isolated", lambda cmd, **k: (asked.append(cmd[0]), process_pool.SubprocessResult(-4, "", "", 0.1))[1])
    with pytest.raises(RuntimeError, match="newer CPU.*AMV_STT_WHISPER_BIN"):
        create_engine("whisper", device="cpu").transcribe(str(tmp_path / "user.wav"))
    assert asked[-1] == str(program)
    monkeypatch.setenv("AMV_STT_WHISPER_BIN", str(tmp_path / "gone"))
    with pytest.raises(FileNotFoundError, match="AMV_STT_WHISPER_BIN"):
        create_engine("whisper", device="cpu")._get_binary_path()
