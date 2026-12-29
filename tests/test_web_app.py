# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""The live web app: it has a microphone and no login, so other web sites must not reach it."""
import http.client
import json
import re
import struct
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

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
