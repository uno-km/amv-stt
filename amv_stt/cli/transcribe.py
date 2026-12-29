# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
import sys

from amv_stt import create_engine
from amv_stt.export.json_export import save_json, to_json
from amv_stt.export.srt import save_srt, to_srt
from amv_stt.export.vtt import save_vtt, to_vtt


def resolve_safe_output_path(path: str) -> str:
    if not path:
        return path
    import os
    from pathlib import Path
    p = Path(path)
    if str(p).startswith("/tmp") and not os.access("/tmp", os.W_OK):
        fallback_dir = os.environ.get("TMPDIR") or os.path.expanduser("~/tmp") or "."
        os.makedirs(fallback_dir, exist_ok=True)
        safe_path = os.path.join(fallback_dir, p.name)
        print(f"[*] Notice: Root '/tmp' is read-only on Android. Safe redirected output to: '{safe_path}'", file=sys.stderr)
        return safe_path
    out_dir = os.path.dirname(os.path.abspath(path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    return path


def refuse_overwriting_input(output: str, audio: str) -> None:
    """--output must not be the audio file itself."""
    import os
    if output and os.path.exists(output) and os.path.exists(audio) and os.path.samefile(output, audio):
        raise ValueError(f"--output is the input audio file '{audio}'. It would be overwritten; name another file.")
    if output and not output.startswith("/tmp"):  # /tmp has its own rule in resolve_safe_output_path
        # Tried now: after minutes of recognition the text would be lost
        existed = os.path.exists(output)
        os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
        with open(output, "a", encoding="utf-8"):
            pass
        if not existed:
            os.remove(output)


def note_if_empty(text: str, audio: str) -> None:
    """Silence is a valid result, but an empty output alone does not say that it was one."""
    if not text.strip():
        print(f"[!] No speech was recognized in '{audio}'. The transcript is empty.", file=sys.stderr)


def require_audio_file(audio: str) -> None:
    """Fail before any model is downloaded when there is nothing to transcribe."""
    import os
    if not os.path.isfile(audio):
        raise FileNotFoundError(f"Input audio file not found: '{audio}'")


def run_transcribe(args):
    require_audio_file(args.file)
    refuse_overwriting_input(args.output, args.file)

    # Collect all extra kwargs
    extra_kwargs = {}
    if getattr(args, "prompt", None):
        extra_kwargs["prompt"] = args.prompt
    if getattr(args, "temperature", None) is not None:
        extra_kwargs["temperature"] = args.temperature
    extra_kwargs["beam_size"] = getattr(args, "beam_size", None) if getattr(args, "beam_size", None) is not None else 1
    if getattr(args, "translate", False):
        extra_kwargs["translate"] = True
    if getattr(args, "extra_args", None):
        extra_kwargs["extra_args"] = args.extra_args
    if getattr(args, "split_mode", None) is not None:
        extra_kwargs["split_mode"] = True
    elif getattr(args, "no_split_mode", False):
        extra_kwargs["split_mode"] = False
    if getattr(args, "optimize_1", False):
        extra_kwargs["optimize_1"] = True
    if getattr(args, "rpc", None):
        extra_kwargs["rpc"] = args.rpc
    if getattr(args, "tensor_split", None):
        extra_kwargs["tensor_split"] = args.tensor_split
    if getattr(args, "cluster_rpc_servers", None):
        extra_kwargs["cluster_rpc_servers"] = args.cluster_rpc_servers
    if getattr(args, "cluster_split_mode", None):
        extra_kwargs["cluster_split_mode"] = args.cluster_split_mode
    if getattr(args, "cluster_tensor_split", None):
        extra_kwargs["cluster_tensor_split"] = args.cluster_tensor_split

    from amv_stt.models.hub import ModelHub
    from amv_stt.models.registry import get_default_model

    target_engine = getattr(args, "engine", "whisper")
    target_model = getattr(args, "model", None) or get_default_model(target_engine)
    ModelHub.ensure_model_interactive(target_engine, target_model)

    engine = create_engine(
        engine=target_engine,
        model=target_model,
        device=getattr(args, "device", "auto"),
        lang=args.lang or "ko",
        threads=args.threads,
        vad=args.vad,
        quantization=args.quantization,
        **extra_kwargs
    )

    if getattr(args, "verbose", False):
        print(f"Transcribing {args.file} using {args.engine} with config {engine.get_info()}...", file=sys.stderr)

    result = engine.transcribe(args.file, **extra_kwargs)
    note_if_empty(result.text, args.file)

    if args.output:
        out_path = resolve_safe_output_path(args.output)
        if args.format == "srt":
            save_srt(result, out_path)
        elif args.format == "vtt":
            save_vtt(result, out_path)
        elif args.format == "json":
            save_json(result, out_path)
        else:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(result.text)
        print(f"Output saved to {out_path}", file=sys.stderr)
    else:
        if args.format == "srt":
            print(to_srt(result))
        elif args.format == "vtt":
            print(to_vtt(result))
        elif args.format == "json":
            print(to_json(result))
        else:
            print(result.text)
