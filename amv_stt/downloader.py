# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""
AMEVA Unified Model Downloader for amv-stt.
"""
import os
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
from .models.hub import ModelHub
from .models.registry import MODEL_REGISTRY
from .hardware import get_unified_model_search_dirs

AVAILABLE_MODELS = {
    "tiny": {"name": "ggml-tiny.bin", "size_mb": 75, "desc": "Whisper Tiny (Fastest)"},
    "base": {"name": "ggml-base.bin", "size_mb": 142, "desc": "Whisper Base (Recommended Default)"},
    "small": {"name": "ggml-small.bin", "size_mb": 466, "desc": "Whisper Small (High Precision)"},
}

def _clean_name(model_name: str) -> str:
    return model_name.lower().replace("whisper-", "").replace("ggml-", "").replace(".bin", "")

def resolve_model_path(model_name: str = "base") -> Path:
    """Path of a whisper model: the file that is there, or where a download would put it."""
    clean = _clean_name(model_name)
    fname = AVAILABLE_MODELS.get(clean, {}).get("name", f"ggml-{clean}.bin")

    for d in get_unified_model_search_dirs("stt"):
        cand = d / fname
        if cand.is_file():
            return cand.resolve()

    return Path(ModelHub._get_model_path("whisper", clean))

def download_model(model_name: str = "base", output_dir: Optional[Path] = None, force: bool = False) -> Path:
    """Download a whisper model of the registry into the model folder, or into output_dir."""
    clean = _clean_name(model_name)
    url = MODEL_REGISTRY["whisper"].get(clean, {}).get("url", "")
    fname = url.rsplit("/", 1)[-1] or f"ggml-{clean}.bin"
    dest = os.path.join(str(output_dir), fname) if output_dir else ""
    return Path(ModelHub.ensure_model("whisper", clean, dest=dest, force=force))

def list_models() -> List[Dict[str, Any]]:
    return [{"id": k, **v} for k, v in AVAILABLE_MODELS.items()]

def verify_file_sha256(file_path: Union[str, Path], expected_sha256: str) -> bool:
    """Standard Unified SHA-256 Checksum Verifier for amv-stt."""
    return ModelHub.verify_integrity(str(file_path), expected_sha256)

