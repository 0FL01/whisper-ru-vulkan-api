# Project: whisper-ru

ASR (Automatic Speech Recognition) API server for OpenCode — provides Russian-language
speech-to-text for dictating prompts to agents. Runs `dvislobokov/whisper-large-v3-turbo-russian`
via whisper.cpp with Vulkan GPU acceleration on AMD Radeon 780M, exposed through an
OpenAI-compatible HTTP API on `127.0.0.1:8001`.

Tech stack: Python 3.12 / FastAPI (proxy) · C++ whisper.cpp (ASR, Vulkan backend) ·
Docker (single container, Ubuntu 24.04) · Silero VAD v6.2.0 · GGML Q5_K quantized whisper model

## Workspace Overview

- `server.py` — FastAPI proxy: OpenAI-compatible `/v1/*` + Nemotron-style `/asr` endpoints. Owns zero model logic, forwards to internal whisper-server.
- `Dockerfile` — whisper-api image build: apt deps → whisper.cpp (Vulkan+FFmpeg) → Python deps → scripts → CMD `start-api`.
- `docker-compose.yml` — Single `whisper-api` service (port `127.0.0.1:8001:8001`, `/dev/dri`, model volume).
- `scripts/start-api` — Entrypoint: launches whisper-server (bg, 127.0.0.1:8080) + uvicorn (fg, 0.0.0.0:8001), signal handling.
- `scripts/prepare-model` — Idempotent HF GGML artifact download; source conversion/quantization only with `PREPARE_MODEL_FROM_SOURCE=true`.
- `scripts/check-vulkan` — Verifies Vulkan device is visible inside container.
- `scripts/measure-rtf` — Benchmarks RTF (real-time factor) on a given audio file.
- `scripts/transcribe` — CLI transcription via whisper-cli with ffmpeg preprocessing.
- `.smoke/smoke.sh` — 10 checks against a running server.
- `requirements-server.txt` — FastAPI/uvicorn/httpx/python-multipart.
- `hf-model-repo/` — Template files for a separate Hugging Face model repository (model card + LFS attributes). Do not put model weights in this code repo.

## Where To Look

- `server.py` — All API surface. Start here for any endpoint, VAD param, or response-format change.
- `scripts/start-api` — Process lifecycle, whisper-server flags (`--convert`, `--vad-model`).
- `Dockerfile` — Build order, system deps, Vulkan ICD path, VAD model location.
- `docker-compose.yml` — Runtime env vars, volumes, device passthrough, service topology.

## Architectural Invariants

- **whisper-api: single container, two processes.** whisper-server (internal 127.0.0.1:8080) + uvicorn proxy (exposed 0.0.0.0:8001). Never split whisper-server and uvicorn into separate services — confirmed 130 MiB RAM vs 329 MiB for two containers.
- **Proxy owns no model logic.** `server.py` only translates HTTP contracts and forwards to whisper-server `POST /inference`. No inference code in Python.
- **No LLM post-processing runtime.** Dictation returns raw ASR output only; llama.cpp/Gemma normalization was removed because tests showed it hurts prompt quality.
- **Model files are NOT in the image.** They live in `./models/` (mounted volume). `prepare-model` downloads the published GGML Q5_K artifact idempotently by default.
- **Model files are NOT tracked in git.** Keep `models/`, `.cache/`, local `audio/`, and `out/` artifacts out of commits. Publish GGML `.bin` files only through a separate Hugging Face model repo with Git LFS.
- **Upstream build inputs are pinned.** Dockerfile build args `WHISPER_CPP_REF` and `OPENAI_WHISPER_REF` pin exact commits; do not revert to floating `main`/`HEAD` clones.
- **Vulkan only.** No ROCm/HIP, no CUDA, no `--gpus all`. GPU access via `/dev/dri` device passthrough. VK_ICD_FILENAMES must point to `radeon_icd.json` (not `radeon_icd.x86_64.json` on Ubuntu 24.04).
- **VAD is default-on per transcription request.** Model loads at startup (`--vad-model` flag); the proxy explicitly forwards `vad=true` unless the client sends `vad=false` / `X-VAD: false`. Do not enable whisper-server's global `--vad` default — use proxy-owned per-request forwarding.
- **API bound to localhost only.** `127.0.0.1:8001` on host — no external exposure. This is a dictation backend for local agents, not a public service.
- **Q5_K is the default quant.** Benchmarked 35% faster RTF (0.059 vs 0.091) than Q5_0 with same quality.

## Key Subsystems

### API Proxy (`server.py`)

- Endpoints: `GET /health`, `GET /health/upstream`, `POST /asr`, `POST /asr/raw`, `GET /v1/models`, `POST /v1/audio/transcriptions`
- VAD params: `vad`, `vad_threshold`, `vad_min_silence_duration_ms`, `vad_min_speech_duration_ms`, `vad_speech_pad_ms` — form fields for `/asr`+`/v1`, headers (`X-VAD*`) for `/asr/raw`
- OpenAI error envelope on `/v1/*` (status, error.type, error.message, error.code)
- `_proxy_inference()` is the single chokepoint — all transcription endpoints funnel through it to whisper-server
- `_transcribe_raw_pcm()` handles `/asr/raw` PCM contract, size check, WAV conversion, and VAD forwarding
- When changing: ensure VAD params forwarded on all transcription endpoints; verify smoke tests pass

### whisper-server (internal)

- Binary: `whisper-server` (whisper.cpp v1.9.1), symlinked to `/usr/local/bin/`
- Flags: `--host 127.0.0.1 --port 8080 -m <model> -l ru -t <threads> --convert --tmp-dir /tmp --vad-model <vad>`
- `--convert` enables ffmpeg transcoding of any audio format → 16kHz WAV internally
- API: `GET /health`, `POST /inference` (multipart, field `file`)

### Model Pipeline (`scripts/prepare-model`)

- Default: `MECHUK/whisper-large-v3-turbo-russian` HF model repo → `models/ggml-large-v3-turbo-russian-q5_k.bin` (548 MB)
- Source rebuild: set `PREPARE_MODEL_FROM_SOURCE=true` to download `dvislobokov/whisper-large-v3-turbo-russian`, convert to GGML F16, then quantize
- CPU PyTorch is installed for source conversion only, never used for inference
- Idempotent: skips download/build if output exists

## Development Practices

- Build image: `docker compose build`
- Start server: `docker compose up -d`
- Health check: `curl http://127.0.0.1:8001/health`
- Smoke tests: `bash .smoke/smoke.sh http://127.0.0.1:8001`
- Prepare model (first run): `docker compose run --rm whisper-api prepare-model`
- Check Vulkan: `docker compose run --rm whisper-api check-vulkan`
- Measure RTF: `docker compose run --rm whisper-api measure-rtf /audio/sample.wav`
- CLI transcribe: `docker compose run --rm whisper-api transcribe /audio/sample.wav`
- Stop: `docker compose down`
- No host-side Python/Node — all runs inside Docker.

## Where To Find Details

- `README.md` — Full API docs (Russian), VAD parameter reference, dictation use-case architecture, troubleshooting, acceptance criteria.
