"""
Model registry containing known models for amv-stt engines.
"""

from typing import Any, Dict, List, Optional

__all__ = ["MODEL_REGISTRY", "get_model_info", "list_models", "get_default_model"]

MODEL_REGISTRY = {
    "whisper": {
        "tiny": {"url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.bin", "sha256": "be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21", "size": "75MB", "description": "Whisper Tiny (ggml)"},
        "tiny.en": {"url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en.bin", "sha256": "921e4cf8686fdd993dcd081a5da5b6c365bfde1162e72b08d75ac75289920b1f", "size": "75MB", "description": "Whisper Tiny English (ggml)"},
        "base": {"url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin", "sha256": "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe", "size": "142MB", "description": "Whisper Base (ggml)"},
        "base.en": {"url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin", "sha256": "a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002", "size": "142MB", "description": "Whisper Base English (ggml)"},
        "small": {"url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin", "sha256": "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b", "size": "466MB", "description": "Whisper Small (ggml)"},
        "small.en": {"url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en.bin", "sha256": "c6138d6d58ecc8322097e0f987c32f1be8bb0a18532a3f88f734d1bbf9c41e5d", "size": "466MB", "description": "Whisper Small English (ggml)"},
        "small-q5_1": {"url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-q5_1.bin", "sha256": "ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb", "size": "182MB", "description": "Whisper Small Q5_1 (Quantized)"},
        "medium": {"url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.bin", "sha256": "6c14d5adee5f86394037b4e4e8b59f1673b6cee10e3cf0b11bbdbee79c156208", "size": "1.5GB", "description": "Whisper Medium (ggml)"},
        "medium.en": {"url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium.en.bin", "sha256": "cc37e93478338ec7700281a7ac30a10128929eb8f427dda2e865faa8f6da4356", "size": "1.5GB", "description": "Whisper Medium English (ggml)"},
        "medium-q5_0": {"url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium-q5_0.bin", "sha256": "19fea4b380c3a618ec4723c3eef2eb785ffba0d0538cf43f8f235e7b3b34220f", "size": "539MB", "description": "Whisper Medium Q5_0 (Quantized)"},
        "large-v3-turbo": {"url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin", "sha256": "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69", "size": "1.6GB", "description": "Whisper Large-v3-Turbo (Ultra-Accuracy)"},
        "large-v3-turbo-q5_0": {"url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin", "sha256": "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2", "size": "560MB", "description": "Whisper Large-v3-Turbo Q5_0 (Quantized)"},
        "turbo": {"url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin", "sha256": "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2", "size": "560MB", "description": "Whisper Large-v3-Turbo Q5_0 (Alias)"},
        "large-v3": {"url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin", "sha256": "64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2", "size": "3.1GB", "description": "Whisper Large-v3 (Full Precision)"},
    },
    "sherpa": {
        "sensevoice-small": {"url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2", "sha256": "7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e", "size": "163MB", "type": "sense-voice", "description": "SenseVoice Small INT8 ONNX (Non-Autoregressive Ultra-Fast STT)"},
        "sensevoice-small-int8": {"url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2", "sha256": "7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e", "size": "163MB", "type": "sense-voice", "description": "SenseVoice Small INT8 ONNX (Non-Autoregressive Ultra-Fast STT)"},
        "sensevoice-small-fp32": {"url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2", "sha256": "", "size": "864MB", "type": "sense-voice", "description": "SenseVoice Small FP32 ONNX"},
        "zipformer-ko": {"url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-korean-2024-06-16.tar.bz2", "sha256": "", "size": "418MB", "type": "streaming-transducer", "description": "Sherpa ONNX Zipformer Korean Streaming"},
        "3dspeaker-campplus": {"url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx", "sha256": "", "size": "28MB", "type": "embedding", "description": "3D Speaker CAM++ Embedding (192-dim)"},
        "pyannote-segmentation-3-0": {"url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2", "sha256": "", "size": "15MB", "type": "segmentation", "description": "PyAnnote Segmentation 3.0 ONNX"},
        "silero-vad": {"url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx", "sha256": "", "size": "2MB", "type": "vad", "description": "Silero VAD ONNX Model"}
    }
}

def get_model_info(engine: str, model_name: str) -> Dict[str, Any]:
    """Get metadata for a specific model."""
    engine_models = MODEL_REGISTRY.get(engine, {})
    if model_name not in engine_models:
        raise ValueError(f"Model {model_name} for engine {engine} not found in registry.")
    return engine_models[model_name]

def list_models(engine: Optional[str] = None) -> List[Dict[str, Any]]:
    """List all models in registry, optionally filtered by engine."""
    results = []
    for eng, models in MODEL_REGISTRY.items():
        if engine and eng != engine:
            continue
        for m_name, info in models.items():
            entry = {"engine": eng, "model_name": m_name}
            entry.update(info)
            results.append(entry)
    return results

def get_default_model(engine: str) -> str:
    """Get a default model name for a given engine."""
    defaults = {
        "whisper": "small",
        "hybrid": "small",
        "sherpa": "sensevoice-small-int8",
    }
    return defaults.get(engine, "small")
