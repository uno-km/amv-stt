# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""What `install --engine diarization` stores must be what `diarize` finds."""
import subprocess
import sys
from pathlib import Path

from amv_stt.models.hub import ModelHub
from amv_stt.platform.installer import EngineInstaller


def test_models_are_found_where_the_hub_stores_them(monkeypatch, tmp_path):
    monkeypatch.setattr(ModelHub, "CACHE_DIR", str(tmp_path))
    assert not EngineInstaller.check_diarization_installed()
    for name in EngineInstaller.DIARIZATION_MODELS:
        Path(ModelHub._get_model_path("sherpa", name)).write_bytes(b"model")
    assert EngineInstaller.check_diarization_installed()


def test_the_hybrid_engine_imports_without_numpy():
    code = "import sys; sys.modules['numpy'] = None; import amv_stt.diarization, amv_stt.engine.hybrid_engine"
    subprocess.run([sys.executable, "-c", code], check=True)
