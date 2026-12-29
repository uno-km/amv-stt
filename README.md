# AMV-STT

> **마이그레이션 안내**: 이 패키지는 `termux-stt`에서 `amv-stt`로 이름이 바뀌었습니다. 기존 `termux-stt` 배포본(PyPI/npm)은 호환을 위해 당분간 유지되나 deprecated 상태이며 더 이상 갱신되지 않습니다. `pip install amv-stt` / `npm install amv-stt`로 전환하십시오.
>
> Android **Termux 환경** 또는 **안드로이드 Linux 커널(루팅 없이 Linux 환경이 구동되는 모든 디바이스)** 에서 동작합니다 — Termux 전용이 아닙니다.

[![PyPI](https://img.shields.io/pypi/v/amv-stt.svg?style=flat-square&color=0369a1)](https://pypi.org/project/amv-stt/)
[![Python](https://img.shields.io/pypi/pyversions/amv-stt.svg?style=flat-square)](https://pypi.org/project/amv-stt/)
[![npm](https://img.shields.io/npm/v/amv-stt.svg?style=flat-square&color=b91c1c)](https://www.npmjs.com/package/amv-stt)
[![npm downloads](https://img.shields.io/npm/dm/amv-stt.svg?style=flat-square&color=b91c1c)](https://www.npmjs.com/package/amv-stt)
[![License](https://img.shields.io/badge/License-Apache_2.0-004499.svg?style=flat-square)](https://github.com/uno-km/amv-stt)

> 온디바이스 음성인식(whisper.cpp, sherpa-onnx)과 화자 분리(PyAnnote 3.0 + CAM++)  
> *On-device speech-to-text (whisper.cpp, sherpa-onnx) and speaker diarization (PyAnnote 3.0 + CAM++). Audio is processed on the device; the engines and models are downloaded on first setup.*

---

## Installation and quick start

```bash
pkg install python python-numpy ffmpeg   # numpy: live speaker labels
pip install amv-stt
amv-stt install                      # whisper.cpp binary (Android ARM64) and the tiny model
amv-stt demo --model tiny            # downloads a 1-minute English sample and transcribes it
```

Your own file:

```bash
amv-stt transcribe meeting.wav --model tiny --lang en
amv-stt transcribe meeting.wav --model tiny --lang ko --format srt --output meeting.srt
```

`transcribe` prints the recognised text (or SRT, VTT, JSON). The default language is `ko` and the default model is `small` (466 MB); `tiny` (75 MB) is the smallest. A missing model is downloaded, after a question when run in a terminal. `amv-stt models list` shows the models.

Speaker diarization needs two more models and the sherpa-onnx binary:

```bash
amv-stt install --engine diarization
amv-stt diarize meeting.wav --speakers 2 --model tiny --lang en
```

It prints one line per segment: `[speaker] [start -> end] text`.

## Python

```python
from amv_stt import create_engine

engine = create_engine("whisper", model="tiny", lang="en")
result = engine.transcribe("meeting.wav")
print(result.text)
print(result.to_srt())

# Speaker diarization (after `amv-stt install --engine diarization`)
hybrid = create_engine("hybrid", model="tiny", lang="en", num_speakers=2)
for seg in hybrid.diarize("meeting.wav").segments:
    print(f"[{seg.speaker}] {seg.start:.1f}-{seg.end:.1f}s {seg.text}")
```

`transcribe()` returns a `TranscriptResult` (`text`, `segments`, `language`, `duration`; `to_json()`, `to_srt()`, `to_vtt()`, `to_rttm()`); `diarize()` returns a `DiarizedResult`, which adds `speakers`.

## Node.js

The npm package runs the Python package, so `pip install amv-stt` and `amv-stt install` are needed as well.

```bash
npm install amv-stt
```

```javascript
const { createEngine } = require('amv-stt');   // `import { createEngine } from 'amv-stt'` also works

async function main() {
  const engine = createEngine('whisper', { model: 'tiny', lang: 'en' });
  const result = await engine.transcribe('meeting.wav');
  console.log(result.text);
  console.log(result.toSrt());

  const hybrid = createEngine('hybrid', { model: 'tiny', lang: 'en' });
  const diarized = await hybrid.diarize('meeting.wav', 2);
  for (const seg of diarized.segments) {
    console.log(`[${seg.speaker}] ${seg.start.toFixed(1)}-${seg.end.toFixed(1)}s ${seg.text}`);
  }
}

main();
```

## GPU

`--device auto` uses the CPU when `amv-runtime` is not installed, and the GPU route when it is; that route needs a whisper-cli built with Vulkan. On Mali GPUs `auto` uses the CPU, because the engine is not reliable there. `--device cpu` always uses the CPU, `--device vulkan` stops with an error when the GPU cannot be used.

```bash
pip install "amv-stt[gpu]"
ameva install --modality stt
amv-stt transcribe meeting.wav --model tiny --device vulkan
```

## Microphone, web app and benchmark

```bash
amv-stt listen --model tiny --lang en --duration 30
amv-stt live --engine hybrid --model tiny --speakers 2
amv-stt app --port 8765
amv-stt benchmark --audio meeting.wav --model tiny
amv-stt doctor
```

`listen` records with `termux-microphone-record` (`pkg install termux-api` and the Termux:API app; `ffmpeg` converts the recording). `listen --diarize`, `live` and `app` read the microphone with `ffmpeg` (or `parec`/`arecord`) and use `termux-microphone-record` when that gives no audio. `listen --diarize` and `live` label speakers with `--engine whisper` or `hybrid`; sherpa has no live labels. `app` can be opened on this device only (`http://localhost:8765`). `--network` opens it to other devices, which can then start the microphone and read the transcript: use it with `--api-key`. Give `--allow-host NAME` if you open it by a name instead of an address.

## Access, records and connectors

`amv-stt app` serves this device only. `--network --api-key auto` opens it to other devices with a key. The terminal and a folder record who connects and what they do, and `--connector my_file.py` or `--webhook URL` add your own functions. All options: `docs/SERVER.md` in the repository, or `amv-stt app --help`.

## Options

Shared options of `demo`, `transcribe`, `listen`, `live`, `app`, `web`, `diarize`, `benchmark`: `--engine` (whisper/hybrid/sherpa) [whisper], `-m`, `--model`, `-d`, `--device`, `--backend`, `-b` (auto/gpu/vulkan/opencl/cpu) [auto], `--gpu`, `--cpu`, `--lang` [ko], `--threads`, `--vad`, `--quantization` (none/q4_0/q5_1/q8_0/f16) [q5_1], `--prompt`, `--temperature`, `--beam-size`, `-bs` [1], `--translate`, `--extra-args`, `--split-mode`, `-sm`, `--hybrid`, `--no-split-mode`, `--optimize-1`, `--rpc`, `-ts`, `--tensor-split`, `--cluster-rpc-servers`, `--cluster-split-mode`, `--cluster-tensor-split`, `--verbose`

| Command | Options [default] |
| :--- | :--- |
| `install` | `-y`, `--yes`, `--engine` (whisper/sherpa/diarization/all), `--diarization`, `--all` |
| `demo` | shared, `--format` (text/json/srt/vtt) [text], `--output` |
| `transcribe` | shared, `file`, `--demo`, `--format` (text/json/srt/vtt) [text], `--output` |
| `listen` | shared, `--duration`, `--diarize`, `--speakers` [2], `--chunk-sec` [2.0] |
| `live` | shared, `--duration`, `--diarize` [True], `--speakers` [2], `--chunk-sec` [2.0] |
| `app` | shared, `--host` [127.0.0.1], `--allow-host`, `--port` [8765], `--speakers` [2] |
| `web` | shared, `--host` [127.0.0.1], `--allow-host`, `--port` [8765], `--speakers` [2] |
| `diarize` | shared, `file`, `--speakers` [2], `--format` (text/json/rttm) [text], `--speed-mode` (accurate/balanced/fast) [balanced], `--window-shift-ratio`, `--output` |
| `models` | `action` (list/download/remove), `extra_args`, `--model`, `--engine` [whisper] |
| `doctor` | - |
| `benchmark` | shared, `--audio` **required** |

`component`, `model` and `instance` commands are added when `amv-component-sdk` is installed. `--vad` and `--quantization` currently have no effect with the whisper engine (choose a quantized model name such as `small-q5_1` instead). The `--rpc`, `--tensor-split` and `--cluster-*` values are for multi-device setups and were not verified.

---

## Official Documentation & Benchmarks
- [Official Architecture & API Reference](https://ameva.pro/lib/stt/)
- [Ecosystem Metrics & Registry Stats](https://ameva.pro/foundation/metrics)
- [AMEVA Open-Source Foundation Portal](https://ameva.pro/foundation/index.html)

---

## License
Licensed under the Apache-2.0 License. Copyright (c) 2026 Eunho Kim ([@uno-km](https://github.com/uno-km)).
