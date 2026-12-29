# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""Lightweight zero-dependency Web & PWA server for live STT and online diarization."""

import ipaddress
import json
import logging
import os
import queue
import select
import socket
import sys
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Sequence

from amv_stt.exceptions import RuntimeRequiredError

from amv_stt.hardware import get_optimal_threads

logger = logging.getLogger(__name__)

MAX_BODY = 1024 * 1024  # one request: 30 seconds of audio
MAX_BUFFERED_AUDIO = 32 * 1024 * 1024  # about 17 minutes that wait for the engine
MAX_EVENT_CLIENTS = 32
PAGE_POLICY = (  # the page has inline script and style, and loads nothing from elsewhere
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; "
    "manifest-src 'self'; img-src data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
)
LOOPBACK = ("127.0.0.1", "::1", "localhost")

from amv_stt._serverkit import ServerKit, ServerOptionError, ServerOptions

__all__ = ["STTWebAppServer", "run_web_app"]


class STTSession:
    """Manages active live recording session and connected browser event clients."""

    def __init__(self, engine_name: str = "hybrid", model: Optional[str] = None, lang: str = "ko", num_speakers: int = 2,
                 threads: Optional[int] = None, device: str = "auto") -> None:
        self.threads = threads or get_optimal_threads()
        self.device = device
        self.engine_name = engine_name
        self.model = model
        self.lang = lang
        self.num_speakers = num_speakers

        self.is_recording = False
        self.audio_source = "device"  # 'device' or 'browser'
        self.start_time: Optional[float] = None
        self.history: List[Dict[str, Any]] = []
        self.speaker_names: Dict[str, str] = {}
        self.active_speakers: set = set()

        self.clients: List[queue.Queue] = []
        self._lock = threading.RLock()  # state changes are announced while it is held, so in their order
        self._worker_thread: Optional[threading.Thread] = None
        # Of the current recording: no more audio is taken, and: what was taken is thrown away
        self._stop_event = threading.Event()
        self._discard_event = threading.Event()
        self.is_finishing = False  # stopped, and the queued audio is still being transcribed

        # Audio ingestion queue for browser streaming
        self.audio_buffer = queue.Queue()
        self._buffered_bytes = 0
        self.last_error = ""

        # Engine & Diarizer
        self._diarizer = None
        self._engine = None
        self._init_engine()

    def _init_engine(self) -> None:
        self.engine_error = ""
        try:
            from amv_stt import create_engine
            from amv_stt.diarization.online_diarizer import OnlineSpeakerDiarizer

            self._diarizer = OnlineSpeakerDiarizer(
                num_speakers=self.num_speakers,
                sample_rate=16000,
                threshold=0.60,
                threads=self.threads,
            )
            self._engine = create_engine(
                engine=self.engine_name,
                model=self.model or "tiny",
                lang=self.lang,
                threads=self.threads,
                device=self.device,
                num_speakers=self.num_speakers,
            )
            logger.info("STTSession: Engine & Diarizer initialized successfully")
        except RuntimeRequiredError:
            raise  # a GPU was asked for: the CLI explains it and exits, like the other commands
        except Exception as exc:
            self.engine_error = f"{type(exc).__name__}: {exc}"
            logger.error("STTSession: Failed to initialize STT engine: %s", self.engine_error)

    def add_client(self) -> Optional[queue.Queue]:
        """A queue for one browser, or None when too many are connected."""
        q = queue.Queue(maxsize=100)
        with self._lock:
            if len(self.clients) >= MAX_EVENT_CLIENTS:
                return None
            self.clients.append(q)
        return q

    def remove_client(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self.clients:
                self.clients.remove(q)

    def broadcast(self, event_type: str, data: Dict[str, Any]) -> None:
        payload = f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        with self._lock:
            for q in list(self.clients):
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    pass

    def rename_speaker(self, old_name: str, new_name: str) -> None:
        with self._lock:
            self.speaker_names[old_name] = new_name
            for seg in self.history:
                if seg.get("raw_speaker") == old_name:
                    seg["speaker"] = new_name
        self.broadcast("speaker_renamed", {"old_name": old_name, "new_name": new_name})

    def start_recording(self, source: str = "device") -> None:
        """Start one recording. Raises RuntimeError with the reason if nothing could be transcribed."""
        if source not in ("device", "browser"):
            raise ValueError("source must be 'device' or 'browser'")
        if self._engine is None or self._diarizer is None:
            raise RuntimeError(f"The speech engine is not available ({self.engine_error})")
        with self._lock:
            if self.is_recording:
                return
            self._discard_event.set()  # an earlier recording must not write into this one
            self.is_recording = True
            self.is_finishing = False
            self.audio_source = source
            self.start_time = time.time()
            self._stop_event = threading.Event()  # an earlier worker keeps its own events
            self._discard_event = threading.Event()
            self.audio_buffer = queue.Queue()
            self._buffered_bytes = 0
            loop = self._device_record_loop if source == "device" else self._browser_audio_loop
            self._worker_thread = threading.Thread(
                target=self._run_worker, args=(loop, self._stop_event, self._discard_event), daemon=True)
            self._worker_thread.start()
            self._announce_state()

    @property
    def state(self) -> str:
        if self.is_recording:
            return "recording"
        return "finishing" if self.is_finishing else "idle"

    def _announce_state(self) -> None:
        self.broadcast("session_state", {"is_recording": self.is_recording, "state": self.state, "source": self.audio_source})

    def _run_worker(self, loop, stop_event: threading.Event, discard_event: threading.Event) -> None:
        """Run a recording loop; when it ends by itself, the recording has ended for everyone."""
        reason, failed = "The microphone gave no more audio.", False
        try:
            loop(stop_event, discard_event)
        except Exception as exc:
            logger.exception("Recording stopped by an error")
            reason, failed = f"{type(exc).__name__}: {exc}", True
        with self._lock:
            if discard_event.is_set():
                return
            if not stop_event.is_set():
                self.report_failure(f"Recording stopped. {reason}")
                self.stop_recording()
            elif failed:
                self.report_failure(f"The end of the recording was not transcribed. {reason}")
            self.is_finishing = False
            self._announce_state()

    def report_failure(self, message: str) -> None:
        self.last_error = message
        self.broadcast("failure", {"message": message})

    def stop_recording(self) -> None:
        """Take no more audio. What is queued is still transcribed."""
        with self._lock:
            if not self.is_recording:
                return
            self.is_recording = False
            self.is_finishing = True
            self._stop_event.set()
            self._announce_state()

    def shutdown(self) -> None:
        """Stop and throw away what is queued."""
        with self._lock:
            self.stop_recording()
            self._discard_event.set()
            self.is_finishing = False

    def ingest_browser_audio(self, pcm_bytes: bytes) -> bool:
        """Queue audio of the browser. False when the engine is too far behind."""
        with self._lock:
            if not self.is_recording or self.audio_source != "browser":
                return True
            if self._buffered_bytes + len(pcm_bytes) > MAX_BUFFERED_AUDIO:
                return False
            self._buffered_bytes += len(pcm_bytes)
            self.audio_buffer.put(pcm_bytes)
            return True

    def _process_audio_chunk(self, pcm_bytes: bytes, start_sec: float, end_sec: float,
                             discard_event: Optional[threading.Event] = None) -> None:
        discard_event = discard_event or threading.Event()
        if not self._diarizer or not self._engine or discard_event.is_set():
            return

        # 1. Online Diarization
        spk_seg = self._diarizer.process_chunk(pcm_bytes, start_sec=start_sec, end_sec=end_sec)
        if not spk_seg.is_speech:
            return

        raw_spk = spk_seg.speaker
        disp_spk = self.speaker_names.get(raw_spk, raw_spk)
        self.active_speakers.add(raw_spk)

        # 2. Transcribe Chunk
        import tempfile
        import wave
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
            with wave.open(tmp_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(pcm_bytes)

        text = ""
        try:
            whisper_eng = getattr(self._engine, "_whisper", self._engine)
            res = whisper_eng.transcribe(tmp_path)
            text = res.text.strip()
        except Exception as exc:
            logger.warning("Transcribe chunk error: %s", exc)
            if not discard_event.is_set():
                self.report_failure(f"A part of the audio could not be transcribed. {type(exc).__name__}: {exc}")
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        if text:
            record = {
                "id": len(self.history) + 1,
                "start": round(start_sec, 2),
                "end": round(end_sec, 2),
                "raw_speaker": raw_spk,
                "speaker": disp_spk,
                "text": text,
                "confidence": round(spk_seg.confidence, 2),
                "timestamp": time.strftime("%H:%M:%S"),
            }
            with self._lock:
                if discard_event.is_set():  # a new recording began while the engine was busy
                    return
                self.history.append(record)
                self.broadcast("segment", record)

    def _device_record_loop(self, stop_event: threading.Event, discard_event: threading.Event) -> None:
        from amv_stt.audio.mic import MicCapture
        mic = MicCapture()
        chunk_sec = 2.0
        time_offset = 0.0

        stream_iter = (
            mic.stream_continuous(chunk_sec=chunk_sec)
            if hasattr(mic, "stream_continuous")
            else mic.stream(chunk_sec=chunk_sec)
        )

        for chunk_bytes in stream_iter:
            if discard_event.is_set():
                break
            dur = len(chunk_bytes) / (16000 * 2)
            # The chunk in which "stop" was pressed is still part of the recording
            self._process_audio_chunk(chunk_bytes, time_offset, time_offset + dur, discard_event)
            time_offset += dur
            if stop_event.is_set():
                break

    def _browser_audio_loop(self, stop_event: threading.Event, discard_event: threading.Event) -> None:
        chunk_sec = 2.0
        bytes_needed = int(16000 * 2 * chunk_sec)
        accumulator = bytearray()
        time_offset = 0.0

        audio = self.audio_buffer
        while not discard_event.is_set():
            try:
                stopped = stop_event.is_set()  # read first: after "stop" nothing is added to the queue
                data = audio.get_nowait() if stopped else audio.get(timeout=0.5)
            except queue.Empty:
                if stopped:
                    break
                continue
            with self._lock:
                if audio is self.audio_buffer:
                    self._buffered_bytes -= len(data)
            accumulator.extend(data)
            while len(accumulator) >= bytes_needed and not discard_event.is_set():
                chunk = bytes(accumulator[:bytes_needed])
                del accumulator[:bytes_needed]
                self._process_audio_chunk(chunk, time_offset, time_offset + chunk_sec, discard_event)
                time_offset += chunk_sec

        rest = bytes(accumulator[:len(accumulator) // 2 * 2])
        if rest:
            self._process_audio_chunk(rest, time_offset, time_offset + len(rest) / (16000 * 2), discard_event)

    def export_text(self, fmt: str = "txt") -> str:
        with self._lock:
            items = list(self.history)

        if fmt == "srt":
            lines = []
            for i, item in enumerate(items, 1):
                s_h, s_m = divmod(int(item["start"]), 3600)
                s_m, s_s = divmod(s_m, 60)
                s_ms = int((item["start"] % 1) * 1000)

                e_h, e_m = divmod(int(item["end"]), 3600)
                e_m, e_s = divmod(e_m, 60)
                e_ms = int((item["end"] % 1) * 1000)

                lines.append(f"{i}")
                lines.append(f"{s_h:02d}:{s_m:02d}:{s_s:02d},{s_ms:03d} --> {e_h:02d}:{e_m:02d}:{e_s:02d},{e_ms:03d}")
                lines.append(f"[{item['speaker']}] {item['text']}\n")
            return "\n".join(lines)
        elif fmt == "json":
            return json.dumps(items, ensure_ascii=False, indent=2)
        else:
            return "\n".join(f"[{item['timestamp']}] [{item['speaker']}]: {item['text']}" for item in items)


# For the records: what a request does, and what the page asks for all the time.
_ACTIONS = {
    ("GET", "/"): "open the page",
    ("GET", "/api/events"): "follow the transcript",
    ("GET", "/api/export"): "download the transcript",
    ("POST", "/api/mic/start"): "start the recording",
    ("POST", "/api/mic/stop"): "stop the recording",
    ("POST", "/api/stream_audio"): "send sound",
    ("POST", "/api/rename_speaker"): "rename a speaker",
    ("POST", "/api/clear"): "clear the transcript",
}
_STATUS_POLLS = ("/api/status", "/manifest.json")


class WebAppHandler(BaseHTTPRequestHandler):
    """HTTP & SSE Request handler for amv-stt Web/PWA App."""

    session: STTSession = None
    static_dir: str = ""

    def log_message(self, format, *args):
        # Suppress noisy access log in standard console
        pass

    # A client that stops sending gives its thread back after this time.
    timeout = 30
    allowed_hosts: frozenset = frozenset()

    def _refused(self) -> bool:
        """Answer requests of other web sites with 403.

        There is no login, so the browser of a user must not be a way in for a page from elsewhere:
        neither by a request with a foreign Origin nor by a foreign name that points to this address.
        """
        origin = self.headers.get("Origin")
        reason = ""
        try:
            host = urllib.parse.urlsplit("//" + self.headers.get("Host", "")).hostname or ""
            target = urllib.parse.urlsplit(self.path).path
            origin_host = None if origin is None else urllib.parse.urlsplit(origin).netloc.lower()
        except ValueError:  # "http://[" and the like
            self.close_connection = True
            self._json_response({"ok": False, "error": "The address of the request cannot be read."}, HTTPStatus.BAD_REQUEST)
            return True
        if not self._is_own_host(host):
            reason = f"Unknown host name '{host[:100]}'. Open the page by its address, or start with --allow-host NAME."
        elif origin is not None and origin_host != self.headers.get("Host", "").lower():
            reason = "Requests of other web sites are refused."
        elif self.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site") and target != "/":
            reason = "Requests of other web sites are refused."
        if reason:
            self.close_connection = True
            self._json_response({"ok": False, "error": reason}, HTTPStatus.FORBIDDEN)
        return bool(reason)

    def _is_own_host(self, host: str) -> bool:
        if host in LOOPBACK or host in self.allowed_hosts:
            return True
        if self.server.server_address[0] in LOOPBACK:
            return False
        try:
            ipaddress.ip_address(host)
            return True  # an address cannot be pointed somewhere else, a name can
        except ValueError:
            return False

    def _read_body(self) -> Optional[bytes]:
        """The request body, or None after an error answer."""
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0 or "Transfer-Encoding" in self.headers:
            status, error = HTTPStatus.BAD_REQUEST, "A valid Content-Length is required."
        elif length > MAX_BODY:
            status, error = HTTPStatus.REQUEST_ENTITY_TOO_LARGE, f"The limit is {MAX_BODY} bytes."
        else:
            body = self.rfile.read(length)
            if len(body) == length:
                return body
            status, error = HTTPStatus.BAD_REQUEST, "The request ended too early."
        self.close_connection = True
        self._json_response({"ok": False, "error": error}, status)
        return None

    def _read_json(self) -> Optional[Dict[str, Any]]:
        body = self._read_body()
        if body is None:
            return None
        try:
            data = json.loads(body.decode("utf-8") or "{}")
        except (ValueError, RecursionError):
            data = None
        if not isinstance(data, dict):
            self._json_response({"ok": False, "error": "The body must be a JSON object."}, HTTPStatus.BAD_REQUEST)
            return None
        return data

    def do_GET(self) -> None:
        if self._refused():
            return
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path

        if path == "/":
            self._serve_file(os.path.join(self.static_dir, "index.html"), "text/html; charset=utf-8")
        elif path == "/manifest.json":
            self._serve_manifest()
        elif path == "/api/events":
            self._serve_sse()
        elif path == "/api/status":
            self._json_response({
                "is_recording": self.session.is_recording,
                "state": self.session.state,
                "audio_source": self.session.audio_source,
                "duration": round(time.time() - self.session.start_time, 1) if self.session.start_time else 0,
                "history_count": len(self.session.history),
                "speakers": sorted(list(self.session.active_speakers)),
                "speaker_names": self.session.speaker_names,
                "engine_error": self.session.engine_error,
                "last_error": self.session.last_error,
            })
        elif path == "/api/export":
            query = urllib.parse.parse_qs(parsed.query)
            fmt = query.get("format", ["txt"])[0]
            if fmt not in ("txt", "srt", "json"):
                self._json_response({"ok": False, "error": "format must be txt, srt or json"}, HTTPStatus.BAD_REQUEST)
                return
            content = self.session.export_text(fmt).encode("utf-8", "replace")
            ext = fmt
            mime = "application/json" if fmt == "json" else "text/plain; charset=utf-8"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Disposition", f"attachment; filename=meeting_transcript.{ext}")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if self._refused():
            return
        path = urllib.parse.urlsplit(self.path).path

        if path == "/api/mic/start":
            data = self._read_json()
            if data is None:
                return
            source = data.get("source", "device")
            try:
                self.session.start_recording(source=source)
            except ValueError as exc:
                self._json_response({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except RuntimeError as exc:
                self._json_response({"ok": False, "error": str(exc)}, HTTPStatus.SERVICE_UNAVAILABLE)
            else:
                self._json_response({"ok": True, "is_recording": True, "source": self.session.audio_source})

        elif path == "/api/mic/stop":
            if self._read_body() is None:
                return
            self.session.stop_recording()
            self._json_response({"ok": True, "is_recording": False})

        elif path == "/api/stream_audio":
            # Direct binary PCM upload from browser WebAudio API
            pcm_bytes = self._read_body()
            if pcm_bytes is None:
                return
            if self.session.ingest_browser_audio(pcm_bytes):
                self._json_response({"ok": True, "bytes": len(pcm_bytes)})
            else:
                self._json_response({"ok": False, "error": "The engine is too far behind the audio."}, HTTPStatus.SERVICE_UNAVAILABLE)

        elif path == "/api/rename_speaker":
            data = self._read_json()
            if data is None:
                return
            old_name, new_name = data.get("old_name"), data.get("new_name")
            if not all(isinstance(name, str) and 0 < len(name.strip()) <= 100 for name in (old_name, new_name)):
                self._json_response({"ok": False, "error": "old_name and new_name must be texts of 1 to 100 characters."}, HTTPStatus.BAD_REQUEST)
                return
            if old_name not in self.session.active_speakers:
                self._json_response({"ok": False, "error": "There is no speaker with this name."}, HTTPStatus.NOT_FOUND)
                return
            self.session.rename_speaker(old_name, new_name.strip())
            self._json_response({"ok": True})

        elif path == "/api/clear":
            if self._read_body() is None:
                return
            with self.session._lock:
                self.session.history.clear()
            self.session.broadcast("history_cleared", {})
            self._json_response({"ok": True})

        else:
            self.close_connection = True
            self.send_error(HTTPStatus.NOT_FOUND)

    def _serve_file(self, filepath: str, mime: str) -> None:
        if not os.path.exists(filepath):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        with open(filepath, "rb") as f:
            data = f.read()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Security-Policy", PAGE_POLICY)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def _serve_manifest(self) -> None:
        manifest = {
            "name": "Termux STT Live Diarizer",
            "short_name": "STT Live",
            "start_url": "/",
            "display": "standalone",
            "background_color": "#0f172a",
            "theme_color": "#0ea5e9",
            "icons": [
                {
                    "src": "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='%230ea5e9'%3E%3Cpath d='M12 14c1.66 0 3-1.34 3-3V5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3z'/%3E%3Cpath d='M17 11c0 2.76-2.24 5-5 5s-5-2.24-5-5H5c0 3.53 2.61 6.43 6 6.92V21h2v-3.08c3.39-.49 6-3.39 6-6.92h-2z'/%3E%3C/svg%3E",
                    "sizes": "192x192 512x512",
                    "type": "image/svg+xml"
                }
            ]
        }
        self._json_response(manifest)

    def _client_gone(self) -> bool:
        """The browser closed its side: the socket is readable and has nothing to read."""
        try:
            readable = select.select([self.connection], [], [], 0)[0]
            return bool(readable) and not self.connection.recv(1, socket.MSG_PEEK)
        except OSError:
            return True

    def _serve_sse(self) -> None:
        q = self.session.add_client()
        if q is None:
            self._json_response({"ok": False, "error": "Too many open pages."}, HTTPStatus.SERVICE_UNAVAILABLE)
            return
        try:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            # Initial history
            with self.session._lock:
                init_data = json.dumps({
                    "is_recording": self.session.is_recording,
                    "state": self.session.state,
                    "history": self.session.history,
                    "speaker_names": self.session.speaker_names,
                }, ensure_ascii=False)
            self.wfile.write(f"event: init\ndata: {init_data}\n\n".encode("utf-8", "replace"))
            self.wfile.flush()

            last_write = time.monotonic()
            while True:
                try:
                    msg = q.get(timeout=0.5)
                except queue.Empty:
                    msg = None
                if self._client_gone():  # a reloaded page gives its place back at once
                    break
                if msg is None and time.monotonic() - last_write < 15.0:
                    continue
                self.wfile.write(b": heartbeat\n\n" if msg is None else msg.encode("utf-8", "replace"))
                self.wfile.flush()
                last_write = time.monotonic()
        except (ConnectionError, TimeoutError):
            pass
        finally:
            self.close_connection = True
            self.session.remove_client(q)

    def _json_response(self, obj: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8", "replace")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _Server(ThreadingHTTPServer):
    request_queue_size = 128  # the default of 5 drops connections when many clients come at once
    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError)):
            logger.debug("Connection of %s ended: %s", client_address, exc)
        else:
            logger.error("Request of %s failed", client_address, exc_info=exc)


class _ServerV6(_Server):
    address_family = socket.AF_INET6


class STTWebAppServer:
    """Manages the lifecycle of the Termux STT Web App server."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        engine: str = "hybrid",
        model: Optional[str] = None,
        lang: str = "ko",
        num_speakers: int = 2,
        allowed_hosts: Sequence[str] = (),
        threads: Optional[int] = None,
        device: str = "auto",
        options: Optional[ServerOptions] = None,
    ) -> None:
        """``options``: who may connect, records and connectors. Without them the server keeps no records."""
        self.host = host
        self.port = port
        current_dir = os.path.dirname(os.path.abspath(__file__))
        self.static_dir = os.path.join(current_dir, "static")
        if not os.path.isfile(os.path.join(self.static_dir, "index.html")):
            raise FileNotFoundError(f"The web page is missing from this installation: {self.static_dir}")

        handler = type("WebAppHandler", (WebAppHandler,), {})  # own session for every server object
        handler.static_dir = self.static_dir
        handler.allowed_hosts = frozenset(name.lower() for name in allowed_hosts)
        self.kit = ServerKit("amv-stt", options, _ACTIONS, _STATUS_POLLS) if options is not None else None
        if self.kit:
            handler = self.kit.attach(handler)
        server_class = _ServerV6 if ":" in self.host else _Server
        self.httpd = server_class((self.host, self.port), handler)  # first: a port in use should not cost a model load
        self.port = self.httpd.server_address[1]
        self.session = handler.session = STTSession(
            engine_name=engine, model=model, lang=lang, num_speakers=num_speakers, threads=threads, device=device)

    def start(self) -> None:
        print("=" * 65)
        print(" [AMV-STT Live Web/PWA App] Server Running")
        print("=" * 65)
        local = "[::1]" if self.host == "::1" else "localhost"
        if self.kit:
            for line in self.kit.banner(self.host, self.port):
                print(f" • {line}")
        else:
            print(f" • Local Access:    http://{local}:{self.port}")
        if self.kit:
            pass
        elif self.host in LOOPBACK:
            print(" • Network Access:  off (this device only; --host 0.0.0.0 opens it)")
        else:
            address = f"[{self.host}]" if ":" in self.host and self.host != "::" else self._get_lan_ip()
            print(f" • Network Access:  http://{address}:{self.port}")
            print("   There is no login: everyone on this network can record with this device and read the transcript.")
        if self.session.engine_error:
            print(f" • Engine:          NOT AVAILABLE - {self.session.engine_error}")
        print(f" • Engine Profile:  {self.session.engine_name} ({self.session.lang})")
        print(f" • Max Speakers:    {self.session.num_speakers}")
        print("=" * 65)
        print("Press Ctrl+C to terminate.")

        try:
            if self.kit:
                self.kit.start(self.host, self.port)
            self.httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down AMV-STT Web App...")
        finally:
            self.session.shutdown()
            self.httpd.server_close()
            if self.kit:
                self.kit.close()

    def _get_lan_ip(self) -> str:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except Exception:
            return "127.0.0.1"


def run_web_app(args: Any) -> None:
    try:
        options = ServerOptions.from_args("amv-stt", args)
        _start(args, options)
    except ServerOptionError as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        sys.exit(2)


def _start(args: Any, options: ServerOptions) -> None:
    server = STTWebAppServer(
        options=options,
        host=options.host(getattr(args, "host", "127.0.0.1")),
        port=getattr(args, "port", 8765),
        engine=getattr(args, "engine", "hybrid"),
        model=getattr(args, "model", None),
        lang=getattr(args, "lang", "ko"),
        num_speakers=getattr(args, "speakers", 2),
        allowed_hosts=getattr(args, "allow_host", None) or (),
        threads=getattr(args, "threads", None),
        device=getattr(args, "device", "auto"),
    )
    server.start()
