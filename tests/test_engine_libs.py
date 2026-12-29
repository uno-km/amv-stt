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
