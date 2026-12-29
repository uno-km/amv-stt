# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""The Node.js package: a stand-in `amv_stt` shows what it runs."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from amv_stt.cli import main as cli

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")

SCRIPT = """
const { createEngine } = require(process.argv[2]);
const [engine, method, audio] = process.argv.slice(3);
createEngine(engine)[method](audio)
  .then((r) => console.log(JSON.stringify({ text: r.text })))
  .catch((e) => console.log(JSON.stringify({ error: e.message })));
"""


@pytest.fixture
def node(tmp_path):
    package = tmp_path / "amv_stt" / "cli"
    package.mkdir(parents=True)
    (tmp_path / "amv_stt" / "__init__.py").write_text("")
    (package / "__init__.py").write_text("")
    (package / "main.py").write_text(
        "import json, os, sys\n"
        "print(os.environ.get('FAKE_OUTPUT') or json.dumps({'text': json.dumps(sys.argv[1:] + ['한글'], ensure_ascii=False),"
        " 'segments': []}, ensure_ascii=False))\n", encoding="utf-8")
    (tmp_path / "run.js").write_text(SCRIPT)

    def call(engine, method, audio, **env):
        done = subprocess.run(
            ["node", "run.js", str(ROOT / "index.js"), engine, method, audio], cwd=tmp_path, capture_output=True,
            env={**os.environ, "PYTHONPATH": str(tmp_path), "PYTHON": sys.executable, **env}, timeout=60)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout.decode("utf-8"))

    return call


@pytest.mark.parametrize("engine,method", [
    ("whisper", "transcribe"), ("sherpa", "transcribe"), ("sherpa", "diarize"), ("hybrid", "diarize")])
def test_a_path_that_starts_with_a_dash_is_a_path(node, engine, method, monkeypatch):
    argv = json.loads(node(engine, method, "-h")["text"])
    assert argv[-3:] == ["--", "-h", "한글"]

    parsed = []
    for name in ("run_transcribe", "run_diarize"):
        monkeypatch.setattr(cli, name, parsed.append)
    monkeypatch.setattr(sys, "argv", ["amv-stt", *argv[:-1]])
    cli._run_cli()
    assert parsed[0].file == "-h" and parsed[0].format == "json"


@pytest.mark.parametrize("engine", ["whisper", "sherpa", "hybrid"])
def test_a_missing_python_rejects(node, engine):
    assert "cannot run Python" in node(engine, "transcribe", "a.wav", PYTHON="no-such-python")["error"]


@pytest.mark.parametrize("engine", ["whisper", "sherpa", "hybrid"])
def test_output_that_is_not_a_result_is_not_a_transcript(node, engine):
    answer = node(engine, "transcribe", "a.wav", FAKE_OUTPUT="Downloading model...")
    assert "not a result" in answer["error"]


def test_the_programs_use_the_same_python_lookup(tmp_path):
    for script in ("bin/cli.js", "bin/amv-stt.js"):
        done = subprocess.run(["node", str(ROOT / script), "--version"], capture_output=True, timeout=60,
                              env={**os.environ, "PYTHON": "no-such-python"})
        assert done.returncode == 1 and b"no-such-python" in done.stderr
