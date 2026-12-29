# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""A download that did not arrive whole leaves nothing that counts as a model (local server only)."""
import hashlib
import io
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

import amv_stt
from amv_stt import downloader
from amv_stt.models.hub import ModelHub
from amv_stt.models.registry import MODEL_REGISTRY

MODEL = b"ggml" + bytes(range(256)) * 40


@pytest.fixture
def server():
    state = SimpleNamespace(body=MODEL, length=None, hits=0)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state.hits += 1
            self.send_response(200)
            self.send_header("Content-Length", str(state.length or len(state.body)))
            self.end_headers()
            self.wfile.write(state.body)
            self.close_connection = True

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    yield state
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture(autouse=True)
def folder(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(ModelHub, "CACHE_DIR", str(tmp_path / "models"))
    return tmp_path / "models"


def test_a_cut_download_is_refused(server, folder, capsys):
    server.length = len(MODEL) * 2
    with pytest.raises(ValueError, match="ended early"):
        ModelHub.ensure_model("whisper", "my", url=server.url + "ggml-my.bin")
    assert not ModelHub.check_model_installed("whisper", "my")
    assert list((folder / "whisper").iterdir()) == []

    server.length = None
    path = ModelHub.ensure_model("whisper", "my", url=server.url + "ggml-my.bin")
    assert open(path, "rb").read() == MODEL
    assert capsys.readouterr().out == ""  # progress is not a result


def test_a_broken_archive_is_not_installed(server, folder):
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:bz2") as tar:
        for name in ("m/model.onnx", "m/tokens.txt"):
            member = tarfile.TarInfo(name)
            member.size = len(MODEL)
            tar.addfile(member, io.BytesIO(MODEL))
    server.body = packed.getvalue()[:-60]
    name = "my.tar.bz2"
    with pytest.raises(ValueError, match="broken"):
        ModelHub.ensure_model("sherpa", name, url=server.url + name)
    assert not ModelHub.check_model_installed("sherpa", name)
    assert list((folder / "sherpa").iterdir()) == []

    server.body = packed.getvalue()
    unpacked = ModelHub.ensure_model("sherpa", name, url=server.url + name)
    assert unpacked.endswith("m")
    assert not (folder / "sherpa" / "my.part").exists()


def test_the_public_download_functions_work(server, monkeypatch, tmp_path, folder):
    monkeypatch.setitem(MODEL_REGISTRY["whisper"], "base", {
        "url": server.url + "ggml-base.bin", "sha256": hashlib.sha256(MODEL).hexdigest()})

    assert amv_stt.resolve_model_path("base") == folder / "whisper" / "ggml-base.bin"
    path = amv_stt.download_model("whisper-base")
    assert path.read_bytes() == MODEL and amv_stt.resolve_model_path("base").samefile(path)
    amv_stt.download_model("base")
    assert server.hits == 1
    amv_stt.download_model("base", force=True)
    assert server.hits == 2

    other = downloader.download_model("base", output_dir=tmp_path / "out")
    assert other == tmp_path / "out" / "ggml-base.bin" and other.read_bytes() == MODEL


def test_a_failed_run_names_a_model_that_is_not_the_published_file(monkeypatch, tmp_path, folder):
    monkeypatch.setitem(MODEL_REGISTRY["whisper"], "base", {"sha256": hashlib.sha256(MODEL).hexdigest()})
    cached = folder / "whisper" / "ggml-base.bin"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(MODEL[:100])

    assert "models remove --engine whisper --model base" in ModelHub.checksum_note("whisper", "base", str(cached))
    cached.write_bytes(MODEL)
    assert ModelHub.checksum_note("whisper", "base", str(cached)) == ""
