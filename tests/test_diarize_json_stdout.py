# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""`diarize --format json` prints only JSON on stdout (the Node.js package parses it)."""
import argparse
import json
from unittest.mock import MagicMock, patch

from amv_stt.cli.diarize import run_diarize
from amv_stt.export.result import DiarizedResult, Segment


def test_diarize_json_is_alone_on_stdout(capsys, tmp_path):
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    engine = MagicMock()
    engine.diarize.return_value = DiarizedResult(
        text="hi", segments=[Segment(0.0, 1.0, "hi", "Speaker_0")], speakers=["Speaker_0"])
    args = argparse.Namespace(file=str(audio), speakers=2, format="json", output=None, model="tiny")
    with patch("amv_stt.cli.diarize.create_engine", return_value=engine), \
         patch("amv_stt.cli.diarize.ensure_diarization_installed_interactive"), \
         patch("amv_stt.models.hub.ModelHub.ensure_model_interactive"):
        run_diarize(args)
    assert json.loads(capsys.readouterr().out)["segments"][0]["speaker"] == "Speaker_0"
