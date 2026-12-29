# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""An engine keeps its own libraries, whatever other packages put into $PREFIX/lib."""
import io
import os
import tarfile
import urllib.request

import pytest

from amv_stt import hardware
from amv_stt.platform import engine_libs, installer
from amv_stt.platform.installer import EngineInstaller

ELF = b"\x7fELF" + b"\0" * 2000


@pytest.fixture
def prefix(monkeypatch, tmp_path):
    monkeypatch.setattr(installer, "PREFIX_BIN", tmp_path / "bin")
    monkeypatch.setattr(installer, "PREFIX_LIB", tmp_path / "lib")
    monkeypatch.setattr(installer, "XDG_CACHE_HOME", tmp_path / "cache")
    monkeypatch.setattr(engine_libs, "LIB_DIR", tmp_path / "own")
    for name in ("bin", "lib"):
        (tmp_path / name).mkdir()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, data in (("whisper-cli", ELF + b"release"), ("libggml.so.0", ELF + b"ours")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    archive = os.urandom(0) + buffer.getvalue()
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: io.BytesIO(archive + b"\0" * 1024))
    return tmp_path


def test_other_libraries_stay_and_the_engine_uses_its_own(prefix):
    (prefix / "lib" / "libggml.so.0").write_bytes(ELF + b"of amv-llamacpp")
    assert EngineInstaller.install_whisper_cpp()
    assert (prefix / "lib" / "libggml.so.0").read_bytes().endswith(b"of amv-llamacpp")
    assert (prefix / "own" / "libggml.so.0").read_bytes().endswith(b"ours")
    program = str(prefix / "bin" / "whisper-cli")
    assert engine_libs.environment(program, {"LD_LIBRARY_PATH": "/x"})["LD_LIBRARY_PATH"] == f"{prefix / 'own'}:/x"
    assert "LD_LIBRARY_PATH" not in engine_libs.environment("/other/program", {})


def test_an_installation_of_an_earlier_version_gets_its_libraries(prefix):
    (prefix / "bin" / "whisper-cli").write_bytes(ELF + b"release")
    assert EngineInstaller.install_whisper_cpp()
    assert engine_libs.is_stored(prefix / "bin" / "whisper-cli")


def test_a_build_of_the_user_is_neither_replaced_nor_changed(prefix, capsys):
    program = prefix / "bin" / "whisper-cli"
    program.write_bytes(ELF + b"built by the user")
    assert EngineInstaller.install_whisper_cpp()
    assert program.read_bytes().endswith(b"built by the user") and "another build" in capsys.readouterr().out
    assert "LD_LIBRARY_PATH" not in engine_libs.environment(str(program), {})
    assert EngineInstaller.install_whisper_cpp(force=True)
    assert program.read_bytes().endswith(b"release")


@pytest.mark.parametrize("cores,threads", [(1, 1), (3, 3), (8, 4)])
def test_threads_follow_the_cores_of_this_process(monkeypatch, cores, threads):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(cores)), raising=False)
    assert hardware.get_optimal_threads() == threads


@pytest.mark.skipif(not __import__("sys").platform.startswith(("linux", "android")), reason="needs the parent-death signal of Linux")
def test_the_engine_ends_with_the_program():
    import signal
    import subprocess
    import sys
    import time
    code = (
        "import sys, threading, time, os, glob\n"
        "from amv_stt.platform.process_pool import run_isolated\n"
        "threading.Thread(target=run_isolated, args=([sys.executable, '-c', 'import time; time.sleep(60)'],), daemon=True).start()\n"
        "time.sleep(1.5)\n"
        "print(open(f'/proc/self/task/{os.getpid()}/children').read() if os.path.exists(f'/proc/self/task/{os.getpid()}/children') else '', flush=True)\n"
        "time.sleep(60)\n"
    )
    host = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    host.stdout.readline()
    before = _children_of(host.pid)
    assert before
    host.send_signal(signal.SIGKILL)
    host.wait(10)
    time.sleep(0.5)
    assert [pid for pid in before if os.path.exists(f"/proc/{pid}") and _state(pid) != "Z"] == []


def _state(pid):
    with open(f"/proc/{pid}/stat") as stat:
        return stat.read().rsplit(")", 1)[1].split()[0]


def _children_of(parent):
    found = []
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                with open(f"/proc/{entry}/stat") as stat:
                    if int(stat.read().rsplit(")", 1)[1].split()[1]) == parent:
                        found.append(int(entry))
            except (OSError, ValueError):
                continue
    return found
