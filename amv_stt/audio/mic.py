# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""
Microphone capture for Termux using termux-api.
"""

import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from typing import Iterator, Optional

from amv_stt.audio.preprocessor import _check_pure_wav, preprocess

__all__ = ["MicCapture"]

logger = logging.getLogger(__name__)

# Termux has one recorder, and "-q" ends whatever it records: one chunk at a time in this program.
_PHONE_RECORDER = threading.Lock()

class MicCapture:
    """Capture audio from microphone in Termux."""

    def __init__(self):
        self._output_path: Optional[str] = None
        self._is_recording = False

    def start_recording(self, output_path: str, duration: Optional[float] = None, sample_rate: int = 16000) -> None:
        """Start recording using termux-microphone-record."""
        if self._is_recording:
            raise RuntimeError("Already recording.")

        self._output_path = output_path
        cmd = ["termux-microphone-record", "-f", output_path]
        if duration:
            cmd.extend(["-l", str(int(duration))])

        subprocess.run(cmd, check=True)
        self._is_recording = True

    def stop_recording(self) -> None:
        """Stop current recording."""
        if not self._is_recording:
            return

        subprocess.run(["termux-microphone-record", "-q"], check=True)
        self._is_recording = False
        self._output_path = None

    def stream_continuous(
        self,
        duration: Optional[float] = None,
        chunk_sec: float = 1.5,
        sample_rate: int = 16000,
    ) -> Iterator[bytes]:
        """Stream continuous 16kHz mono 16-bit PCM chunks directly via stdout pipe.

        Uses a continuous background subprocess (ffmpeg/parec/arecord) to avoid gaps between chunks.
        A source that gives no audio at all is replaced by termux-microphone-record where that exists.
        Raises RuntimeError with the reason when the source ends before the requested duration.
        """
        bytes_per_second = sample_rate * 2  # 16-bit mono = 2 bytes per sample
        chunk_size = int(bytes_per_second * chunk_sec)
        start_time = time.time()

        cmd = None
        if shutil.which("ffmpeg"):
            # Attempt default OS/Termux audio capture device
            # Android/Linux OpenSL ES, ALSA default, or PulseAudio
            cmd = [
                "ffmpeg",
                "-f", "alsa", "-i", "default",
                "-ar", str(sample_rate),
                "-ac", "1",
                "-f", "s16le",
                "-loglevel", "error",
                "-"
            ]
        elif shutil.which("parec"):
            cmd = ["parec", "--rate", str(sample_rate), "--channels", "1", "--format", "s16le"]
        elif shutil.which("arecord"):
            cmd = ["arecord", "-r", str(sample_rate), "-c", "1", "-f", "S16_LE", "-t", "raw", "-q"]

        if cmd is None:
            yield from self.stream(duration=duration, chunk_sec=chunk_sec, sample_rate=sample_rate)
            return

        received = False
        with tempfile.TemporaryFile() as errors:  # a pipe that nobody reads could stall the source
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errors, bufsize=chunk_size * 2)
            except OSError as exc:
                reason = f"{cmd[0]} could not be started: {exc}"
            else:
                try:
                    while duration is None or (time.time() - start_time) < duration:
                        raw_data = proc.stdout.read(chunk_size)
                        if not raw_data:
                            break
                        received = True
                        yield raw_data
                    else:
                        return
                    proc.wait()
                    errors.seek(0)
                    detail = errors.read().decode("utf-8", errors="replace").strip()[-1000:]
                    reason = f"{cmd[0]} ended with code {proc.returncode}: {detail or 'no message'}"
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=1.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                    proc.stdout.close()

        if received:
            if duration is not None and (time.time() - start_time) >= duration:
                return
            raise RuntimeError(f"The microphone source ended. {reason}")
        if not shutil.which("termux-microphone-record"):
            raise RuntimeError(f"The microphone gave no audio. {reason}")

        logger.warning("The microphone gave no audio (%s). Recording with termux-microphone-record instead.", reason)
        remaining = None if duration is None else duration - (time.time() - start_time)
        try:
            yield from self.stream(duration=remaining, chunk_sec=chunk_sec, sample_rate=sample_rate)
        except (RuntimeError, OSError) as exc:
            raise RuntimeError(f"The microphone gave no audio. {reason}\ntermux-microphone-record failed too: {exc}") from exc

    def stream(self, duration: Optional[float] = None, chunk_sec: float = 2.0, sample_rate: int = 16000) -> Iterator[bytes]:
        """Stream 16kHz PCM chunks from mic."""
        start_time = time.time()

        # Method: Robust chunk-based capture for Termux termux-microphone-record
        while True:
            if duration is not None and (time.time() - start_time) >= duration:
                break

            with tempfile.TemporaryDirectory(prefix="termux_mic_") as folder:
                # Record a chunk
                actual_duration = min(chunk_sec, max(0.5, duration - (time.time() - start_time))) if duration else chunk_sec
                output = ""
                if shutil.which("termux-microphone-record"):
                    # It refuses a file that exists, and it records AAC, not WAV
                    path = os.path.join(folder, "chunk.m4a")
                    with _PHONE_RECORDER:
                        done = subprocess.run(["termux-microphone-record", "-f", path, "-l", str(max(1, int(actual_duration)))], check=False, capture_output=True, text=True)
                        time.sleep(actual_duration)
                        subprocess.run(["termux-microphone-record", "-q"], check=False, capture_output=True)
                    output = done.stdout + done.stderr
                elif shutil.which("ffmpeg"):
                    # Record a short snippet via ffmpeg default audio source
                    path = os.path.join(folder, "chunk.wav")
                    cmd = ["ffmpeg", "-y", "-f", "alsa", "-i", "default", "-t", str(actual_duration), "-ar", str(sample_rate), "-ac", "1", "-c:a", "pcm_s16le", "-v", "error", path]
                    done = subprocess.run(cmd, check=False, capture_output=True, text=True)
                    output = done.stderr
                else:
                    raise RuntimeError("No recording program. Install termux-api (with the Termux:API app) or ffmpeg.")

                if not os.path.exists(path) or os.path.getsize(path) <= 44:
                    raise RuntimeError(
                        "Microphone capture failed to record audio data. "
                        "Ensure microphone permissions are granted and recording utilities "
                        "(termux-api package with termux-microphone-record or ffmpeg) are properly installed. "
                        f"{output.strip()[-1000:]}"
                    )
                if not _check_pure_wav(path, sample_rate, 1):
                    path = preprocess(path, os.path.join(folder, "pcm.wav"), target_sr=sample_rate)
                try:
                    with wave.open(path, "rb") as wf:
                        pcm_data = wf.readframes(wf.getnframes())
                except (wave.Error, EOFError) as wave_err:
                    raise RuntimeError(f"Failed to read recorded microphone WAV: {wave_err}") from wave_err
            if pcm_data:
                yield pcm_data
