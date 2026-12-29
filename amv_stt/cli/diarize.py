# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
import contextlib
import os
import sys
from amv_stt import create_engine
from amv_stt.cli.transcribe import note_if_empty, refuse_overwriting_input, require_audio_file
from amv_stt.export.json_export import save_json, to_json
from amv_stt.export.rttm import save_rttm, to_rttm
from amv_stt.platform.installer import EngineInstaller


def resolve_safe_output_path(path: str) -> str:
    if not path:
        return path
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


def ensure_diarization_installed_interactive() -> bool:
    """Check if diarization models are installed; prompt user interactively if in TTY."""
    if EngineInstaller.check_diarization_installed():
        return True

    with contextlib.redirect_stdout(sys.stderr):  # stdout is for the transcript
        return _offer_diarization_install()


def _offer_diarization_install() -> bool:
    print("\n" + "=" * 65)
    print("[!] Neural Speaker Diarization runtimes / models are not installed.")
    print("    Required models: PyAnnote 3.0 (~15MB) + 3D-Speaker CAM++ (~28MB)")
    print("=" * 65)

    if sys.stdin.isatty():
        try:
            choice = input("Would you like to download and install them now? [y/N]: ").strip().lower()
        except EOFError:
            print("\nOperation cancelled.")
            sys.exit(1)

        if choice in ("y", "yes"):
            print("\n[*] Starting full diarization runtime provisioning...")
            ok = EngineInstaller.install_diarization()
            if ok:
                print("[+] Diarization runtimes successfully installed! Resuming operation...\n")
                return True
            else:
                print("[-] Failed to provision diarization runtimes.")
                sys.exit(1)

    print("\n[-] Error: Diarization models are missing.")
    print("    To install them manually, run:")
    print("        amv-stt install --engine diarization")
    print("    or full install:")
    print("        amv-stt install --all\n")
    sys.exit(1)


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS.ss or HH:MM:SS.ss string."""
    m, centis = divmod(int(round(seconds * 100)), 6000)
    h, m = divmod(m, 60)
    s = centis / 100
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:05.2f}"
    return f"{m:02d}:{s:05.2f}"


def run_diarize(args):
    require_audio_file(args.file)
    refuse_overwriting_input(args.output, args.file)

    # Interactive check for diarization models
    ensure_diarization_installed_interactive()

    target_engine = getattr(args, "engine", None)
    if target_engine not in ("sherpa", "hybrid"):
        target_engine = "hybrid"

    default_model = "sensevoice-small-int8" if target_engine == "sherpa" else "small"
    target_model = getattr(args, "model", None) or default_model

    # Interactive check / prompt for STT model
    from amv_stt.models.hub import ModelHub
    stt_engine_for_model = "sherpa" if target_engine == "sherpa" else "whisper"
    ModelHub.ensure_model_interactive(stt_engine_for_model, target_model)

    req_device = getattr(args, "device", "auto")
    speed_mode = getattr(args, "speed_mode", "balanced")
    ratio = getattr(args, "window_shift_ratio", None)

    engine = create_engine(
        engine=target_engine,
        model=target_model,
        lang=getattr(args, "lang", "ko"),
        threads=getattr(args, "threads", None),
        vad=getattr(args, "vad", True),
        num_speakers=getattr(args, "speakers", 2),
        device=req_device,
        speed_mode=speed_mode,
        window_shift_ratio=ratio,
    )

    print(f"[*] Diarizing '{args.file}' using engine='{target_engine}' (model='{target_model}', device='{req_device}', speed_mode='{speed_mode}') with {args.speakers} speakers...", file=sys.stderr)
    result = engine.diarize(args.file, num_speakers=args.speakers)
    note_if_empty("".join(seg.text for seg in result.segments), args.file)

    if args.output:
        out_path = resolve_safe_output_path(args.output)
        if args.format == "rttm":
            save_rttm(result, out_path)
        elif args.format == "json":
            save_json(result, out_path)
        else:
            with open(out_path, "w", encoding="utf-8") as f:
                for seg in result.segments:
                    t_start = format_timestamp(seg.start)
                    t_end = format_timestamp(seg.end)
                    f.write(f"[{seg.speaker}] [{t_start} -> {t_end}] {seg.text}\n")
        print(f"Output saved to {out_path}", file=sys.stderr)
    else:
        if args.format == "rttm":
            print(to_rttm(result))
        elif args.format == "json":
            print(to_json(result))
        else:
            for seg in result.segments:
                t_start = format_timestamp(seg.start)
                t_end = format_timestamp(seg.end)
                print(f"[{seg.speaker}] [{t_start} -> {t_end}] {seg.text}")
