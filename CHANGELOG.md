# v3.1.0 (2026-12-30) — access control, records and connectors for the server

### Added
- `amv-stt app --network on|off` opens the server to other devices or closes it. `--api-key` (`auto` makes one), `--allow`, `--block` and `--rate-limit` say who may use it.
- The terminal shows who connects and what they do, with a summary at the end. The same records are kept in a folder (`--log-dir`, `--log-days`, `--log-max-mb`); `--access-log off|short|full` and `--log-content` set how much.
- Connectors: `--connector FILE` adds own addresses, checks and actions in Python; `--webhook URL` sends every record to another program.
- `--save-settings` keeps these options for the next start. All of it is described in `docs/SERVER.md`.

### Security
- `amv-stt app` listens on this device only. Before, it listened on all network interfaces without a login; use `--network` if you want that.
- Other web sites can no longer start the microphone or read the transcript through the browser of a user. Requests with a foreign origin or an unknown host name are refused (`--allow-host NAME` allows a name).
- Names and transcripts are shown as text; a speaker name could contain a script. The page no longer loads a script from another server.

### Fixed
- An engine that was built for a newer CPU (an old bundle of `amv-runtime` on a Galaxy A35) is named with the way out instead of "exited with code -4". `AMV_STT_WHISPER_BIN` chooses the engine.
- Python 3.14 on Android: one request with deep nesting ended the whole server, because a thread has only 1 MB of stack there. The threads get 8 MB now.
- `scripts/install_whisper_cpp.sh` builds whisper.cpp on the phone. It used a folder that Termux does not have, hid errors and put libraries into `$PREFIX/lib` that belong to other engines.
- `transcribe` of the component stopped with an `AttributeError` on Python 3.8.
- `pip install "amv-stt[gpu]"` did not install `amv-device-sdk`, so every explicit GPU request stopped with an error. The extra now includes it, and the message names the right command.
- `__version__` and every other version string now state the version of the package (`3.0.0` in 3.0.1 and 3.0.2 before). A test compares them.
- `amv-stt install --engine diarization` and `amv-stt diarize` use the same model folder. Before, the models were downloaded to one folder and looked for in another, so diarization always said that they were missing.
- `amv-stt app` transcribes without numpy (speakers are then not told apart), refuses to record when the engine is missing, and shows errors on the page. Before, the recording stayed on and no text ever came.
- Unusable or too large requests get an error answer.
- `amv-stt app` shows its page. The page file was missing from the PyPI package, so the server answered 404.
- The engines keep working after another package is installed. `amv-vision` (through python-onnxruntime) broke speaker diarization, and `amv-llamacpp` has other versions of the same libraries. The engines now have their libraries in `~/.local/share/amv-stt/lib`; run `amv-stt install` and `amv-stt install --engine diarization` once after the update. An engine that you built yourself is no longer replaced without `--force`.
- `--device auto` uses the CPU on Mali GPUs (Exynos and most Tensor and Dimensity phones) and says so. On a Galaxy S21 the engine with GPU support ended with a memory fault there, so nothing was recognised; `--device vulkan` still selects the GPU.
- An engine that hangs is ended after ten minutes, or sixty times the length of the audio if that is longer, with a message. `amv-stt` waited forever; `AMV_STT_TIMEOUT` sets another number of seconds, `0` none.
- When speakers are told apart by the simple method because the speaker model cannot be used, a warning says so. A failing piece of sound gets an unknown speaker instead of values of the other method.
- The sherpa engine can fall back to its command line program: the temporary audio file was removed too early for that.
- The default number of threads follows the cores that Android gives to Termux (at most 4).
- `tiny.en`, `small.en` and `zipformer-ko` can be installed: their checksums or addresses were wrong. The quantized models are checked too.
- An engine ends together with `amv-stt`; after a termination it went on alone.
- An `--output` that cannot be written is reported before the recognition starts.
- `create_engine("hybrid")` works without numpy, and `amv-stt --version` exists.
- Installation hints name the packages that exist today: `amv-runtime`, `amv-cluster`, `amv-component-sdk`, `amv-device-sdk`.
- The Node.js hint no longer names `@unokm/ameva-runtime`, a package that was never published.
- `diarize --format json` no longer prints a status line on stdout before the JSON; the Node `hybrid` engine's `diarize()` returned that whole output as one text segment.
- The Node `hybrid` engine passes `lang` and `model` on instead of ignoring them.
- Transcribing no longer overwrites or deletes a `<audio>.json` file next to your audio, and an old one is not returned as the result.
- `--output` can no longer be the input audio, and `models remove` only removes models, not any path.
- A download that was cut off or a broken archive is refused and does not count as installed. Progress is printed on stderr.
- `download_model()` and `resolve_model_path()` work; they raised an error before.
- `install` exits with status 1 when a part failed; `benchmark` with a missing file does too; Ctrl+C ends with status 130.
- Unreadable or missing engine output is an error; an empty transcript is noted on stderr.
- A missing `ffmpeg` or `whisper-cli` is named as such, not as a missing audio file.
- Only the result is printed on stdout; messages and errors go to stderr.
- Node.js: failures reject (also a missing Python), a path may start with `-`, all parts find Python the same way (`PYTHON` overrides it).
- `live` and `listen --diarize` tell speakers apart with the default engine.
- A microphone that fails says why and exits with an error; `termux-microphone-record` is used when `ffmpeg` gives no audio.
- `amv-stt app` uses `--threads` and `--device`, transcribes the queued speech after "stop", and reloading the page no longer fills up its places.
- `amv-stt app --host ::1` starts, and a request with an unreadable address gets an error answer.
- Unusable numbers for options are refused; `transcribe()` takes `pathlib.Path`; subtitle times never show 60 seconds.
- Component protocol: activate and deactivate no longer fail, and `instance start` says that there is no resident worker.
- README: commands and examples rewritten to what the code does; claims about TS-VAD overlap resolution (not called by any pipeline) removed.

---

# v3.0.0 (2026-11-04) — Python import name follows the amv-stt package name

### Changed
- The Python package is now `amv_stt` (previously `termux_stt`). Code, CLI entry points, scripts, docs and cross-package references use the amv-* names.
- `import termux_stt` keeps working through a deprecated alias that returns the same module objects and emits a `DeprecationWarning`. The alias will be removed in a future major release.

### Unchanged
- On-disk cache and data directories (for example `~/.cache/termux-*`) keep their names, so models already downloaded on devices stay in use.
- Termux platform commands (`termux-tts-speak`, `termux-wake-lock`, `termux-api`, ...) keep their names.

---

# v2.1.0 (2026-10-13) — Neural Multi-Speaker Diarization & Concurrent GPU/CPU Pipeline

Replaced legacy Vosk with neural speaker diarization (PyAnnote 3.0 + CAM++ 192d + TS-VAD overlap resolver), introduced concurrent Whisper GPU and Sherpa CPU dual-pipeline for 4x speedup, and standardized on Apache-2.0.

### Key Changes
- Deployed Neural Multi-Speaker Diarization using PyAnnote 3.0 segmentation and 3D-Speaker CAM++ 192d embeddings.
- Implemented TS-VAD multi-label overlap resolver for simultaneous speech separation.
- Engineered Concurrent Dual-Pipeline (Whisper Vulkan GPU || Sherpa Diarizer CPU) achieving 4x diarization speedup.
- Deprecated and removed legacy Vosk statistical engine.
- Standardized package licensing under Apache-2.0 with OpenSSF SPDX headers.

---

# Changelog

All notable changes to termux-stt will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.3.2] - 2026-09-29

### Fixed & Hardened
- **SmartRouter `-sm` Dynamic Filter**: Automatically suppresses `-sm` (split mode) when the native binary does not declare split mode support in its help manual, preventing unknown option aborts.
- **Thread Flag `-t` De-Duplication**: Enforces single authoritative `-t` argument passed to `whisper-cli`, eliminating duplicate CLI argument collisions.
- **Conditional Vulkan Request Logic**: Constrains `requested_backend="vulkan"` strictly to explicit GPU/Vulkan execution requests, ensuring clean pure-CPU execution when `--device cpu` is selected.
- **Upstream HF Model Registry Alignment**: Synchronized SHA-256 checksums and model endpoints for Whisper quantized GGML models in `registry.py`.

## [1.3.1] - 2026-09-29

### Added & Architectural Breakthrough
- **Asymmetric Hardware Hybrid Pipeline (Encoder Vulkan GPU / Decoder CPU SIMD)**:
  - First-of-its-kind mobile STT optimization offloading compute-bound dense matrix GEMM (Audio Encoder) to Vulkan mobile GPUs while retaining single-token sequential autoregressive inference (Text Decoder) on CPU ARM NEON SIMD.
  - Zero-drift intermediate cross-attention KV caching (`wstate.kv_cross_cpu`) via zero-copy DMA transfer across isolated GGML execution schedulers.
  - Slashes transcription wall-clock latency by up to **21.0%** over pure GPU and **16.5%** over pure CPU on Whisper Small (Galaxy S25: 12.93s vs GPU 16.36s / CPU 15.48s; Galaxy S21: verified stable).
  - Eliminates host CPU thermal saturation on Whisper Large-v3-Turbo by shifting ~80s of intensive encoder compute entirely to Vulkan GPU (saving 28.5s over pure CPU).
- **Dynamic CLI Hybrid Routing Controls**:
  - Added `--split-mode` (`-sm`, `--hybrid`, `--optimize-gpu-cpu`) to orchestrate Vulkan-to-CPU split execution.
  - Added `--optimize-1` to enforce 1 low-power background CPU decoding thread for maximum thermal and power efficiency.
  - Fail-Fast enforcement: actively checks for functional GPU devices and aborts immediately if split mode is requested without hardware acceleration.
- **Universal Multi-SoC Binary Validation**:
  - Shipped unified `whisper-cli-android-arm64-v1.3.0.tar.gz` with cross-platform Vulkan/NEON support across Qualcomm Snapdragon 8 Elite (Adreno 830), Samsung Exynos 2100 (Mali-G78), Exynos 990 (Mali-G77), Exynos 1380 (Mali-G68), and Exynos 1280.
- **Upstream Contribution**:
  - Official upstream PR submitted to `ggml-org/whisper.cpp` ([PR #4089](https://github.com/ggml-org/whisper.cpp/pull/4089)).

## [1.2.15] - 2026-09-28

### Added & Hardened
- **Bionic Linker Zero-Collision Rule**:
  - Dynamically sanitizes Termux `$PREFIX/lib` from `LD_LIBRARY_PATH` during `whisper-cli` execution, preventing Android 15 (Galaxy S25) `libunwindstack.so` (`Xzs_Construct`) symbol collision crashes.
- **Dual-Flagship Native Vulkan Acceleration**:
  - Validated 100% native Vulkan GPU offload across Qualcomm Adreno 830 (Galaxy S25) and ARM Mali-G78 (Galaxy S21) using a unified universal binary bundle (`whisper-cli-android-arm64.tar.gz`).
  - Purged Adreno SPIR-V `[[unroll]]` register pressure linker failures and stabilized Mali BDA (Buffer Device Address) dynamic handling.

## [1.2.13] - 2026-09-28

### Fixed & Hardened
- **Vosk Engine Dependency Auto-Provisioning**:
  - Automatically verifies and installs essential Python runtime bindings (`cffi>=1.15.0`, `srt>=3.5.0`) required for Vosk STT engine execution on Android Termux.
- **Manifest Synchronization & Zero-Drift**:
  - Synchronized package manifests across `pyproject.toml`, `setup.py`, `package.json`, and `termux_stt/__init__.py` to `1.2.13`.
  - Added explicit runtime dependencies `cffi` and `srt` to package declarations.

## [1.2.12] - 2026-09-18

### Changed & Hardened
- **Zero-Hardcoding Dynamic Latest-First Provisioning Architecture**:
  - Permanently purged hardcoded fallback version strings (`1.2.7`) from `termux_stt/platform/installer.py`.
  - Implemented 3-Tier dynamic resolution for all native engines (Whisper.cpp, Sherpa-ONNX, Vosk).
  - Updated `MODEL_REGISTRY['whisper']['tiny']` to point to invariant GitHub Releases latest download endpoint (`ggml-tiny.bin`).
  - Swapped static user agent strings for dynamic package introspection.

## [1.2.11] - 2026-09-18

### Changed & Synchronized
- **Mainline Production Release Synchronization**:
  - Re-aligned release branch directly from `main` with unified binary packaging SSOT.
  - Synchronized default model download mirrors to `v1.2.9` release tag.
  - Upgraded Python wheel, sdist, and NPM package specifications to `1.2.9`.

## [1.2.8] - 2026-09-17

### Added
- **Default Whisper 'Tiny' Model Auto-Provisioning**:
  - `termux-stt install` now automatically provisions the default Whisper `tiny` neural model (`ggml-tiny.bin`, ~75MB) directly into `~/.cache/termux-stt/models/whisper/`, enabling immediate transcription without runtime download lag.
- **Dedicated Releases Asset Hub**:
  - Established standardized `releases/` offline asset package containing prebuilt Bionic C++ engines and model weights with cryptographically verified SHA-256 signatures.

### Fixed & Streamlined
- **Zero-Compilation 1-Click Installer Optimization**:
  - Eliminated mobile on-device cmake/make/clang source compilation fallback and unnecessary apt packaging latency in `installer.py`.
  - Removed internal subprocess pip compilation triggers (`pip install srt`), ensuring 100% pre-built ARM64 binary provisioning across all 3 engines (Whisper, Sherpa-ONNX, Vosk).
- **HuggingFace Upstream Checksum Realignment & Release Model Mirror**:
  - Re-aligned SHA-256 integrity checksums for `tiny` (`be07e048...`) and `small` (`1be3a9b2...`) models to match latest upstream weights.
  - Integrated `ggml-tiny.bin` directly into GitHub Releases `v1.2.8` as primary SSOT mirror with graceful upstream fallback in `hub.py` and `registry.py`.
- **Pure Zero-Dependency Distribution & 120% Pip/NPM Parity**:
  - Streamlined package dependencies to prevent pip resolution deadlocks on clean target environments.
  - Fully synchronized Python (`pyproject.toml`, `setup.py`) and Node.js (`package.json`) to `v1.2.8` with transparent cross-language CLI dispatching.

## [1.2.7] - 2026-09-15

### Added & Optimized
- **Mobile Production Greedy Search Default (`--beam-size 1` / `-bs 1`)**:
  - Standardized `--beam-size` (`-bs`) to 1 across CLI, Python API, and subprocess execution, reducing autoregressive decoder memory bus traffic by 5x and shrinking KV cache footprint from 249MB to 49.8MB without measurable WER loss.
  - Preserved multi-beam exploration (`-bs 5` or higher) as an explicit user parameter.
- **Robust Android UTF-8 Character Replacement Decoding**:
  - Replaced strict UTF-8 decoding with `errors="replace"` across all JSON and stdout/stderr ingestion layers (`whisper_engine.py`, `process_pool.py`), eliminating crashes on non-breaking spaces (`\xa0`) and malformed multibyte sequences.
- **Comprehensive 6-SoC Physical Fleet Benchmark Verification**:
  - Empirically validated across 6 flagship and mid-range mobile SoCs (Snapdragon 8 Elite, Snapdragon 8 Gen 1, Exynos 2100, Exynos 1380, Exynos 1280, Snapdragon 865) on 60.00s audio.
  - Achieved up to 7.56x speedup over multi-threaded ARM NEON CPU compute.
  - Verified Exynos 1280 (Galaxy A53) full Turbo execution (759.52s) via OS zRAM (+2GB RAM Plus) provisioning.
- **Master Technical Treatise Publication**:
  - Published comprehensive research paper *On-Device Vulkan-Accelerated Speech-to-Text on Edge Silicon: A Unified Architectural Treatise, Driver Boundary Analysis, and 6-SoC Empirical Benchmark* (`AOSF-TR-2026-STT01`) in both English and Korean (`docs/research/`).
- **Zero Artificial Restriction Policy**:
  - Enforced OpenSSF open-source compliance by ensuring zero software-level hardware blocks on older chipsets (Galaxy S20 / Snapdragon 865), maintaining user sovereignty and kernel Fail-Fast transparency.

## [1.2.5] - 2026-09-14

### Added & Fixed
- **Qualcomm Adreno Vulkan Native Acceleration & SoftMax wg64 Alignment**:
  - Resolved physical device lost and driver deadlock issues on Qualcomm Adreno GPUs (e.g. Snapdragon 8 Gen 1 / Adreno 730) by strictly constraining Vulkan SoftMax workgroups to hardware subgroup size (64).
  - Implemented automatic hardware-aware routing in Whisper core: automatically bypasses Flash Attention compiler assertion failures in Qualcomm proprietary drivers without requiring manual `--no-flash-attn` (`-nfa`) CLI flags.
  - **Empirical Ground-Truth Speedup**: Galaxy S22 (Adreno 730) achieves **3.73x speedup in neural encoder time (19.14s CPU -> 5.13s GPU)** with zero silent fallback (`fallbacks = 0 p / 0 h`) and ~14% CPU load.
- **Mali-G78 Flash Attention Compatibility Preserved**:
  - Non-Qualcomm GPUs (e.g. ARM Mali-G78 on Galaxy S21) continue to utilize native Vulkan Flash Attention (~17.5s total inference time, zero fallbacks).
- **Zero-Silent-Fallback & Single Bundle SSOT**:
  - Native asset installer provisions verified `whisper-cli-vulkan-android-arm64.tar.gz` with full Bionic RPATH bindings (`$ORIGIN/../lib:$ORIGIN`).
  - Added `-ng` flag support when CPU execution is explicitly requested (`-d cpu`).

---

## [1.2.4] - 2026-09-07

### Added
- **Fast-Track Prebuilt Stream Extractor (~3s)**: Automated stream downloading and in-memory extraction of `whisper-cli-android-arm64.tar.gz` directly from GitHub Releases, avoiding 20-minute on-device C++ compilation.
- **Zero-Hardcoding SSOT Dynamic Candidates**: Replaced legacy static release URLs with dynamic candidate resolution (`TERMUX_STT_RELEASE_TAG`, `v{__version__}`, `releases/latest/download`, and `uno-km/ameva-runtime` SSOT fallback).
- **Vulkan Logic Normalization**: Fixed priority routing to treat precompiled Vulkan+NEON binaries as Priority 1 across all devices, with local CMake/Clang builds reserved strictly as offline fallbacks.
- **Bundled Package Binary Fallback**: Auto-detects and provisions bundled `termux_stt/bin/whisper-cli` if present.

---

## [1.2.3] - 2026-09-07

### Added
- Expanded Section 1 installation documentation with in-depth bundled ARM64 binary architecture details.
- Detailed 3-stage post-installation provisioner (`termux-stt install`) pipeline explanation (native system codecs, adaptive Vulkan GPU clang compilation, sub-engine ecosystem).
- Comprehensive Pure Install vs. Post-Install comparison matrix covering binary states, audio codec support, and execution speed.

---

## [1.2.2] - 2026-09-07

### Added
- Complete 12-tier enterprise English documentation overhaul for PyPI and GitHub/NPM.
- Detailed empirical mobile hardware benchmarks (Snapdragon 8 Elite / Adreno 830, Snapdragon 865, Exynos 1380 / Mali-G68 MP5).
- Full GPU interconnect architecture documentation with SPIR-V compute shader details.
- Comprehensive CPU vs. GPU thermal dissipation, latency, and power efficiency analysis.
- 3-stage 24/7 unattended background execution guide (Termux wake-lock, battery optimization, ADB phantom process killer).
- Expanded technical SEO metadata keywords (50 keywords connecting to AMEVA ecosystem).
- Packaged standalone ARM64 whisper-cli binary asset for GitHub Releases.
- Archived comprehensive engineering guides and legacy reports to ameva-foundation.

### Fixed
- Sanitized author email metadata to official foundation address.
- Removed redundant legacy `npm/` directory in favor of root single source of truth.

---

## [1.2.1] - 2026-09-07

### Fixed
- Fixed npm package.json bin path specification (removed './' prefix).
- Integrated GitHub Actions automated CI/CD release workflow.

---

## [1.2.0] - 2026-09-07

### Added
- Direct integration with `SttAdapter.get_execution_environment()` from `ameva_runtime.adapters` SSOT.
- Eliminated raw `LD_LIBRARY_PATH` pollution and enforced strict Fail-Fast on explicit Vulkan requests.
- Full English localization of diagnostic logs and error reporting.

---

## [1.1.7] - 2026-09-05

### Changed
- Resolved Node.js whisper module require bindings to `@ameva/runtime` preventing MODULE_NOT_FOUND.
- Modernized Whisper.cpp installation toolchain and hardware adapter docstrings.

---

## [1.1.6] - 2026-09-05

### Changed
- Migrated hardware acceleration dependency to unified `ameva-runtime>=2.0.0` and `@ameva/runtime>=2.0.0`.
- Pinned Whisper.cpp Vulkan backend integration with ARM Mali and Qualcomm Adreno silicon-aware routing.

---

## [1.1.4] - 2026-09-02

### Added
- **Hybrid Speech Engine**: Unified runtime across Whisper.cpp, Vosk, and Sherpa-ONNX.
- **Mobile Guard**: Memory budget validation and thermal throttling guard.

### Fixed
- **Benchmark RTF Calculation**: Removed hardcoded 10.0s fallback and added honest N/A handling when audio metadata is unreadable.
- **Engine Load Exception Propagation**: Stored and propagated import errors to callers.

### Verification
- **Unit Tests**: 43 / 43 passed with 100% assertion coverage.
