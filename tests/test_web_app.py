# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""The live web app: it has a microphone and no login, so other web sites must not reach it."""
import http.client
import json
import socket
import re
import struct
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from amv_stt.hardware import get_optimal_threads
from amv_stt.web import server as web

SPEECH = struct.pack("<32000h", *([8000, -8000] * 16000))  # 2 seconds


class Engine:
    error = None

    def transcribe(self, path):
        if self.error:
            raise self.error
        return SimpleNamespace(text="hello")


@pytest.fixture
def app(monkeypatch):
    from amv_stt.diarization.online_diarizer import OnlineSpeakerDiarizer

    def init(self):
        self.engine_error = ""
        self._engine, self._diarizer = Engine(), OnlineSpeakerDiarizer(num_speakers=2)

    monkeypatch.setattr(web.STTSession, "_init_engine", init)
    server = web.STTWebAppServer(port=0, allowed_hosts=["phone.example"])
    thread = threading.Thread(target=server.httpd.serve_forever, daemon=True)
    thread.start()
    yield server
    server.session.stop_recording()
    server.httpd.shutdown()
    server.httpd.server_close()


def ask(app, method, path, body=None, **headers):
    connection = http.client.HTTPConnection("127.0.0.1", app.port, timeout=10)
    headers = {k.replace("_", "-"): v for k, v in headers.items()}
    connection.request(method, path, body, headers)
    response = connection.getresponse()
    data = response.read()
    connection.close()
    return response, data


def wait(condition):
    for _ in range(100):
        if condition():
            return True
        time.sleep(0.05)
    return False


def test_it_listens_on_this_device_only_by_default(app):
    assert app.httpd.server_address[0] == "127.0.0.1"


@pytest.mark.parametrize("headers", [
    {"Origin": "https://evil.example"},
    {"Origin": "null"},
    {"Sec_Fetch_Site": "cross-site"},
    {"Host": "evil.example"},  # a foreign name that points to 127.0.0.1
])
def test_other_web_sites_can_neither_record_nor_read(app, headers):
    for method, path in (("POST", "/api/mic/start"), ("GET", "/api/events"), ("GET", "/api/status"), ("GET", "/api/export")):
        assert ask(app, method, path, **headers)[0].status == 403
    assert app.session.is_recording is False


def test_the_own_page_and_an_allowed_name_work(app):
    own = f"127.0.0.1:{app.port}"
    for host in (own, f"localhost:{app.port}", "phone.example"):
        response, data = ask(app, "GET", "/api/status", Host=host, Origin=f"http://{host}")
        assert response.status == 200 and response.getheader("Access-Control-Allow-Origin") is None


def test_speech_is_transcribed_with_and_without_numpy(app, monkeypatch):
    for hidden in (False, True):
        if hidden:
            monkeypatch.setitem(sys.modules, "numpy", None)
        app.session.history.clear()
        assert ask(app, "POST", "/api/mic/start", '{"source": "browser"}')[0].status == 200
        assert ask(app, "POST", "/api/stream_audio", SPEECH)[0].status == 200
        assert wait(lambda: app.session.history), app.session.last_error
        assert app.session.history[0]["text"] == "hello"
        assert ask(app, "POST", "/api/mic/stop")[0].status == 200


def test_a_failed_part_is_reported_and_the_recording_goes_on(app, monkeypatch):
    monkeypatch.setattr(Engine, "error", RuntimeError("engine died"))
    ask(app, "POST", "/api/mic/start", '{"source": "browser"}')
    ask(app, "POST", "/api/stream_audio", SPEECH)
    assert wait(lambda: "engine died" in app.session.last_error)
    monkeypatch.setattr(Engine, "error", None)
    ask(app, "POST", "/api/stream_audio", SPEECH)
    assert wait(lambda: app.session.history)


def test_a_dying_recording_does_not_stay_on(app, monkeypatch):
    monkeypatch.setattr(app.session, "_process_audio_chunk", lambda *a: 1 / 0)
    ask(app, "POST", "/api/mic/start", '{"source": "browser"}')
    ask(app, "POST", "/api/stream_audio", SPEECH)
    assert wait(lambda: not app.session.is_recording)
    assert "ZeroDivisionError" in app.session.last_error


def test_no_engine_means_no_recording(app):
    app.session._engine, app.session.engine_error = None, "model missing"
    response, data = ask(app, "POST", "/api/mic/start")
    assert response.status == 503 and "model missing" in json.loads(data)["error"]


@pytest.mark.parametrize("path,body,headers,status", [
    ("/api/mic/start", "{", {}, 400),
    ("/api/mic/start", "[]", {}, 400),
    ("/api/mic/start", "[" * 100000, {}, 400),
    ("/api/mic/start", b"\xff\xfe", {}, 400),
    ("/api/mic/start", '{"source": "both"}', {}, 400),
    ("/api/mic/start", '{"source": ["device"]}', {}, 400),
    ("/api/mic/start", None, {"Content_Length": "abc"}, 400),
    ("/api/mic/start", None, {"Content_Length": "-1"}, 400),
    ("/api/stream_audio", None, {"Content_Length": "99999999999"}, 413),
    ("/api/rename_speaker", "{}", {}, 400),
    ("/api/rename_speaker", '{"old_name": 1, "new_name": null}', {}, 400),
    ("/api/rename_speaker", '{"old_name": "nobody", "new_name": "x"}', {}, 404),
    ("/nothing", None, {}, 404),
])
def test_unusable_requests_get_an_answer(app, path, body, headers, status):
    assert ask(app, "POST", path, body, **headers)[0].status == status
    assert ask(app, "GET", "/api/status")[0].status == 200


def test_waiting_audio_is_limited(app, monkeypatch):
    monkeypatch.setattr(web, "MAX_BUFFERED_AUDIO", 1000)
    ask(app, "POST", "/api/mic/start", '{"source": "browser"}')
    assert ask(app, "POST", "/api/stream_audio", b"\0" * 2000)[0].status == 503


def test_the_page_loads_nothing_from_elsewhere_and_inserts_text_as_text(app):
    response, data = ask(app, "GET", "/")
    page = data.decode()
    assert response.status == 200 and "default-src 'none'" in response.getheader("Content-Security-Policy")
    assert re.findall(r"""(?:src|href)\s*=\s*["'](?:https?:)?//[^"']+""", page) == []
    for block in re.findall(r"innerHTML = `(.*?)`", page, re.S):
        assert set(re.findall(r"\$\{([^}]*)\}", block)) <= {"style.badge"}


def test_a_port_in_use_is_reported_before_the_engine_is_loaded(app, monkeypatch):
    if sys.platform == "win32":
        pytest.skip("Windows lets two servers share a port")
    monkeypatch.setattr(web, "STTSession", lambda **kw: pytest.fail("engine loaded"))
    with pytest.raises(OSError):
        web.STTWebAppServer(port=app.port)


@pytest.fixture
def slow(monkeypatch):
    """The engine waits in every part until it is let go."""
    gate, entered = threading.Event(), threading.Event()

    def transcribe(self, path):
        entered.set()
        assert gate.wait(10)
        return SimpleNamespace(text="hello")

    monkeypatch.setattr(Engine, "transcribe", transcribe)
    yield SimpleNamespace(gate=gate, entered=entered)
    gate.set()


def status(app):
    return json.loads(ask(app, "GET", "/api/status")[1])


def record_and_stop(app, slow):
    ask(app, "POST", "/api/mic/start", '{"source": "browser"}')
    for part in (SPEECH, SPEECH, SPEECH[:32000]):
        ask(app, "POST", "/api/stream_audio", part)
    assert slow.entered.wait(10)
    ask(app, "POST", "/api/mic/stop")
    return app.session._worker_thread


def test_stop_transcribes_what_is_queued(app, slow):
    worker = record_and_stop(app, slow)
    assert status(app)["state"] == "finishing" and status(app)["is_recording"] is False
    ask(app, "POST", "/api/stream_audio", SPEECH)  # after "stop": not part of the recording
    slow.gate.set()
    worker.join(10)
    assert [(s["start"], s["end"]) for s in app.session.history] == [(0, 2), (2, 4), (4, 5)]
    assert status(app)["state"] == "idle"


def test_a_new_recording_throws_the_old_queue_away(app, slow):
    worker = record_and_stop(app, slow)
    ask(app, "POST", "/api/mic/start", '{"source": "browser"}')
    slow.gate.set()
    worker.join(10)
    assert not worker.is_alive() and app.session.history == []
    assert status(app)["state"] == "recording"


def test_the_server_end_throws_the_queue_away(app, slow):
    worker = record_and_stop(app, slow)
    app.session.shutdown()
    slow.gate.set()
    worker.join(10)
    assert not worker.is_alive() and app.session.history == []


def test_the_device_chunk_in_which_stop_was_pressed_is_kept(app, monkeypatch):
    from amv_stt.audio.mic import MicCapture

    def chunks(self, **kw):
        yield SPEECH
        app.session.stop_recording()
        yield SPEECH
        pytest.fail("read after stop")

    monkeypatch.setattr(MicCapture, "stream_continuous", chunks)
    ask(app, "POST", "/api/mic/start", '{"source": "device"}')
    app.session._worker_thread.join(10)
    assert len(app.session.history) == 2 and app.session.last_error == ""


def test_reloaded_pages_do_not_keep_the_event_places(app):
    def open_page():
        connection = http.client.HTTPConnection("127.0.0.1", app.port, timeout=10)
        connection.request("GET", "/api/events")
        response = connection.getresponse()
        return response.status, response, connection

    pages = [open_page() for _ in range(web.MAX_EVENT_CLIENTS)]
    assert open_page()[0] == 503
    for _, response, connection in pages:
        response.close()
        connection.close()
    assert wait(lambda: not app.session.clients)


@pytest.mark.parametrize("request_head", [
    "GET http://[ HTTP/1.1\r\nHost: localhost",
    "POST http://[ HTTP/1.1\r\nHost: localhost",
    "GET /api/status HTTP/1.1\r\nHost: [",
    "GET /api/status HTTP/1.1\r\nHost: localhost\r\nOrigin: http://[",
])
def test_an_address_that_cannot_be_read_gets_400(app, caplog, request_head):
    with socket.create_connection(("127.0.0.1", app.port), timeout=10) as raw:  # http.client refuses to send these
        raw.sendall(request_head.encode() + b"\r\n\r\n")
        assert raw.recv(100).split()[1] == b"400"
    assert caplog.records == []


def test_it_listens_on_ipv6(app):
    try:
        server = web.STTWebAppServer(host="::1", port=0)
    except OSError as exc:
        if isinstance(exc, socket.gaierror):
            raise
        pytest.skip(f"no IPv6 on this machine: {exc}")
    thread = threading.Thread(target=server.httpd.serve_forever, daemon=True)
    thread.start()
    try:
        connection = http.client.HTTPConnection("::1", server.port, timeout=10)
        connection.request("GET", "/api/status")
        assert connection.getresponse().status == 200
        connection.close()
    finally:
        server.httpd.shutdown()
        server.httpd.server_close()


@pytest.mark.parametrize("argv,expected", [
    (["app", "--threads", "7", "--cpu"], {"threads": 7, "device": "cpu"}),
    (["web", "--gpu"], {"threads": get_optimal_threads(), "device": "gpu"}),  # as many as suit the device
])
def test_threads_and_device_reach_the_engine(monkeypatch, argv, expected):
    from amv_stt.cli import main as cli

    created = {}
    monkeypatch.setattr("amv_stt.create_engine", lambda **kw: created.update(kw) or Engine())
    monkeypatch.setattr(web.STTWebAppServer, "start", lambda self: self.httpd.server_close())
    monkeypatch.setattr(sys, "argv", ["amv-stt", *argv, "--port", "0"])
    cli._run_cli()
    assert {key: created[key] for key in expected} == expected


def test_access_options_reach_the_server(monkeypatch, tmp_path, capsys):
    from amv_stt._serverkit import ServerOptions

    monkeypatch.setattr(web.STTSession, "_init_engine", lambda self: setattr(self, "engine_error", "none"))
    server = web.STTWebAppServer(port=0, options=ServerOptions(api_key="secret", log_dir=str(tmp_path)))
    threading.Thread(target=server.httpd.serve_forever, daemon=True).start()
    try:
        assert ask(server, "GET", "/api/status")[0].status == 401
        assert ask(server, "GET", "/", X_API_Key="secret")[0].status == 200
        assert ask(server, "POST", "/api/clear", b"{}", X_API_Key="secret")[0].status == 200
        assert ask(server, "POST", "/api/clear", b"{}", X_API_Key="secret", Origin="https://evil.example")[0].status == 403
        out = []
        assert wait(lambda: out.append(capsys.readouterr().out) or "clear the transcript" in "".join(out))
        assert "clear the transcript" in next(tmp_path.glob("access-*.jsonl")).read_text(encoding="utf-8")
    finally:
        server.httpd.shutdown()
        server.httpd.server_close()
        server.kit.close()
