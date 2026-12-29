# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""`listen`/`live`: speakers with --diarize, and a microphone that fails says why (fake programs)."""
import shutil
import struct
import subprocess
import sys
from types import SimpleNamespace

import pytest

from amv_stt.audio.mic import MicCapture
from amv_stt.cli import listen
from amv_stt.export.result import Segment

WAV_WRITER = """
import sys, wave
def write(path):
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
        wf.writeframes(b"\\x01\\x00" * 1600)
"""
NO_ALSA = "import sys; sys.stderr.write('Unknown input format: alsa'); sys.exit(1)"
CONVERT_ONLY = WAV_WRITER + """
if "alsa" in sys.argv:
    sys.stderr.write("Unknown input format: alsa"); sys.exit(1)
write(sys.argv[-1])
"""
RECORDER = """
import os, sys
if "-f" in sys.argv:
    path = sys.argv[sys.argv.index("-f") + 1]
    if os.path.exists(path):
        sys.exit("File already exists")
    open(path, "wb").write(b"aac audio " * 20)  # not a WAV, like the real program
"""
DENIED = "import sys; sys.stderr.write('Permission denied by user') if '-f' in sys.argv else None"


@pytest.fixture
def programs(monkeypatch, tmp_path):
    """Only the given programs exist; each one is a Python script."""
    installed = {}
    real = subprocess.Popen

    class Popen(real):
        def __init__(self, cmd, *args, **kwargs):
            if cmd[0] not in installed:
                raise FileNotFoundError(2, "No such file", cmd[0])
            super().__init__([sys.executable, installed[cmd[0]], *cmd[1:]], *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", Popen)
    monkeypatch.setattr(shutil, "which", lambda name: name if name in installed else None)

    def install(name, code):
        path = tmp_path / f"{name}.py"
        path.write_text(code, encoding="utf-8")
        installed[name] = str(path)

    return install


def test_without_alsa_the_phone_recorder_is_used(programs, caplog):
    programs("ffmpeg", CONVERT_ONLY)
    programs("termux-microphone-record", RECORDER)
    stream = MicCapture().stream_continuous(chunk_sec=0.1)
    assert next(stream) == b"\x01\x00" * 1600 and next(stream)
    stream.close()
    assert "Unknown input format: alsa" in caplog.text


def test_both_sources_fail_and_both_reasons_are_said(programs):
    programs("ffmpeg", NO_ALSA)
    programs("termux-microphone-record", DENIED)
    with pytest.raises(RuntimeError) as info:
        list(MicCapture().stream_continuous(duration=30, chunk_sec=0.1))
    assert "Unknown input format: alsa" in str(info.value) and "Permission denied by user" in str(info.value)


def test_a_source_that_ends_is_an_error(programs):
    programs("ffmpeg", "import sys; sys.stdout.buffer.write(b'ab' * 1600); sys.stderr.write('device unplugged')")
    stream = MicCapture().stream_continuous(chunk_sec=0.1)
    assert next(stream) == b"ab" * 1600
    with pytest.raises(RuntimeError, match="device unplugged"):
        next(stream)


def test_no_fallback_program_means_an_error(programs):
    programs("ffmpeg", NO_ALSA)
    with pytest.raises(RuntimeError, match="gave no audio"):
        list(MicCapture().stream_continuous(chunk_sec=0.1))


@pytest.mark.parametrize("engine_name", ["whisper", "hybrid"])
def test_diarize_gives_speakers(monkeypatch, capsys, engine_name):
    created = []
    engine = SimpleNamespace(
        stream_mic_diarize=lambda **kw: iter([Segment(0, 1, "hi", "Speaker_1")]),
        stream_mic=lambda **kw: pytest.fail("no speakers"))
    monkeypatch.setattr(listen, "create_engine", lambda **kw: created.append(kw) or engine)
    listen.run_listen(SimpleNamespace(engine=engine_name, diarize=True, duration=0, device="cpu"))
    assert created[0]["engine"] == "hybrid" and created[0]["device"] == "cpu"
    assert capsys.readouterr().out == "[0.00 - 1.00] [Speaker_1] hi\n"


def test_diarize_with_sherpa_says_which_engine(monkeypatch):
    monkeypatch.setattr(listen, "create_engine", lambda **kw: pytest.fail("created"))
    with pytest.raises(ValueError, match="--engine whisper or hybrid"):
        listen.run_listen(SimpleNamespace(engine="sherpa", diarize=True, duration=0))


def test_two_recordings_do_not_use_the_phone_recorder_at_once(programs, monkeypatch, tmp_path):
    """A new recording starts while the last chunk of the old one is still being taken."""
    import threading

    busy = tmp_path / "busy"
    programs("ffmpeg", CONVERT_ONLY)
    programs("termux-microphone-record", f"""
import os, sys
busy = {str(busy)!r}
if "-q" in sys.argv:
    os.remove(busy)
elif os.path.exists(busy):
    sys.exit("Recording already in progress!")
else:
    open(busy, "w").close()
    open(sys.argv[sys.argv.index("-f") + 1], "wb").write(b"aac audio " * 20)
""")
    results = []

    def record():
        try:
            results.append(len(next(MicCapture().stream(chunk_sec=0.3))))
        except Exception as exc:
            results.append(exc)

    threads = [threading.Thread(target=record) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert results == [3200] * 3
