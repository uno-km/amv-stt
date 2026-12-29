# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
import ctypes
import logging
import os
import signal
import subprocess
import sys
import time
import wave
from dataclasses import dataclass
from typing import Dict, List, Optional

from amv_stt.platform import engine_libs

logger = logging.getLogger(__name__)

@dataclass
class SubprocessResult:
    returncode: int
    stdout: str
    stderr: str
    duration_sec: float

def _end_with_this_program():
    """What an engine does before it starts: end together with this program, also after SIGKILL.

    The signal is tied to the thread that starts the engine; that thread also waits for it.
    """
    try:
        prctl = ctypes.CDLL(None, use_errno=True).prctl
    except (OSError, AttributeError):  # not Linux or Android
        return None
    parent = os.getpid()

    def setup() -> None:
        prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
        if os.getppid() != parent:
            os._exit(1)  # the program ended before the call above

    return setup


def time_limit(audio_path: str) -> Optional[float]:
    """Seconds an engine may take for this audio: ten minutes, or sixty times its length if that is more.

    AMV_STT_TIMEOUT sets another number of seconds; 0 means no limit.
    """
    wanted = os.environ.get("AMV_STT_TIMEOUT", "").strip()
    if wanted:
        try:
            seconds = float(wanted)
        except ValueError:
            seconds = -1.0
        if not 0 <= seconds < 1e9:
            raise ValueError(f"AMV_STT_TIMEOUT must be a number of seconds (0 = no limit), not {wanted!r}.")
        return seconds or None
    try:
        with wave.open(audio_path, "rb") as audio:
            return max(600.0, 60.0 * audio.getnframes() / audio.getframerate())
    except (OSError, EOFError, wave.Error, ZeroDivisionError):  # the engine will say what is wrong with it
        return 600.0


def run_isolated(cmd: List[str], timeout: Optional[float] = None, env: Optional[Dict[str, str]] = None, max_retries: int = 2) -> SubprocessResult:
    """Run an engine in isolation, handling crashes and retries."""
    if not cmd or not cmd[0]:
        return SubprocessResult(-1, "", "The program was not found.", 0.0)
    env = engine_libs.environment(cmd[0], env)
    for attempt in range(max_retries):
        start_time = time.time()
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=False,
                timeout=timeout,
                env=env,
                check=False,
                preexec_fn=None if sys.platform == "win32" else _end_with_this_program(),
            )
            duration = time.time() - start_time
            if result.returncode < 0:
                # E.g., -11 for SIGSEGV
                logger.error(f"Process crashed with signal {-result.returncode}. Attempt {attempt + 1}/{max_retries}")
                if attempt < max_retries - 1:
                    continue

            stdout_str = (
                result.stdout.decode("utf-8", errors="replace")
                if isinstance(result.stdout, bytes)
                else (result.stdout or "")
            )
            stderr_str = (
                result.stderr.decode("utf-8", errors="replace")
                if isinstance(result.stderr, bytes)
                else (result.stderr or "")
            )

            return SubprocessResult(
                returncode=result.returncode,
                stdout=stdout_str,
                stderr=stderr_str,
                duration_sec=duration
            )
        except subprocess.TimeoutExpired as e:
            duration = time.time() - start_time
            return SubprocessResult(
                returncode=-1,
                stdout="",
                stderr=f"The engine did not finish within {timeout:.0f} seconds and was ended. AMV_STT_TIMEOUT=<seconds> sets another limit.",
                duration_sec=duration
            )
        except Exception as e:
            duration = time.time() - start_time
            logger.exception("Unexpected error running subprocess")
            if attempt < max_retries - 1:
                continue
            return SubprocessResult(
                returncode=-1,
                stdout="",
                stderr=str(e),
                duration_sec=duration
            )

    return SubprocessResult(-1, "", "Failed after retries", 0.0)
