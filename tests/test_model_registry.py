# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
import re
import sys

import pytest

from amv_stt.cli import main as cli
from amv_stt.models.hub import ModelHub
from amv_stt.models.registry import MODEL_REGISTRY


def test_every_whisper_model_has_a_checksum():
    assert [name for name, info in MODEL_REGISTRY["whisper"].items() if not re.fullmatch(r"[0-9a-f]{64}", info["sha256"])] == []


@pytest.mark.parametrize("arguments", [["whisper", "--model", "tiny"], ["whisper", "tiny"], ["tiny"], ["--model", "tiny"]])
def test_all_forms_of_the_download_command_name_the_model(monkeypatch, arguments):
    asked = []
    monkeypatch.setattr(ModelHub, "ensure_model", lambda engine, model: asked.append((engine, model)) or "path")
    monkeypatch.setattr(sys, "argv", ["amv-stt", "models", "download", *arguments])
    cli.main()
    assert asked == [("whisper", "tiny")]


def test_an_unusable_output_is_reported_before_the_recognition(monkeypatch, tmp_path):
    from amv_stt.cli.transcribe import refuse_overwriting_input
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    with pytest.raises(OSError):
        refuse_overwriting_input(str(tmp_path), str(audio))
    refuse_overwriting_input(str(tmp_path / "new" / "b.txt"), str(audio))
    assert not (tmp_path / "new" / "b.txt").exists()
