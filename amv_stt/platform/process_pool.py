# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
import ctypes
import logging
import os
import signal
import subprocess
import sys
import time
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
            logger.error(f"Process timed out after {duration:.2f}s")
            if attempt < max_retries - 1:
                continue
            return SubprocessResult(
                returncode=-1,
                stdout=e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or ""),
                stderr=e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or ""),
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
