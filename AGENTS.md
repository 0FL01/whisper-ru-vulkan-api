# Project: whisper-ru

ASR (Automatic Speech Recognition) API server for OpenCode — provides Russian-language
speech-to-text for dictating prompts to LLM agents. Runs `dvislobokov/whisper-large-v3-turbo-russian`
via whisper.cpp with Vulkan GPU acceleration on AMD Radeon 780M, exposed through an
OpenAI-compatible HTTP API on `127.0.0.1:8001`. Optionally normalizes raw ASR text into
clean coding-agent prompts via an internal llama.cpp server (Gemma 3 1B, Vulkan).

Tech stack: Python 3.12 / FastAPI (proxy) · C++ whisper.cpp (ASR, Vulkan backend) ·
C++ llama.cpp (LLM normalization, Vulkan backend) · Docker (two containers, Ubuntu 24.04) ·
Silero VAD v6.2.0 · GGML Q5_K quantized whisper model · GGML Q4_0 quantized Gemma model

## Workspace Overview

- `server.py` — FastAPI proxy: OpenAI-compatible `/v1/*` + Nemotron-style `/asr` endpoints + LLM prompt normalization. Owns zero model logic, forwards to internal whisper-server and llama-server.
- `Dockerfile` — whisper-api image build: apt deps → whisper.cpp (Vulkan+FFmpeg) → Python deps → scripts → CMD `start-api`.
- `Dockerfile.llama` — llama-llm image build: apt deps → llama.cpp (Vulkan) → symlinks `llama-server`/`llama-cli` to `/usr/local/bin/`.
- `docker-compose.yml` — Two services: `whisper-api` (port `127.0.0.1:8001:8001`, `/dev/dri`, model volume) + `llama-llm` (internal-only, no ports, `/dev/dri`, model volume ro).
- `scripts/start-api` — Entrypoint: launches whisper-server (bg, 127.0.0.1:8080) + uvicorn (fg, 0.0.0.0:8001), signal handling.
- `scripts/prepare-model` — Idempotent HF download → GGML conversion → Q5_K quantization.
- `scripts/check-vulkan` — Verifies Vulkan device is visible inside container.
- `scripts/measure-rtf` — Benchmarks RTF (real-time factor) on a given audio file.
- `scripts/transcribe` — CLI transcription via whisper-cli with ffmpeg preprocessing.
- `.smoke/smoke.sh` — 13 endpoint tests against a running server (includes LLM health, prompt normalization, port isolation).
- `requirements-server.txt` — FastAPI/uvicorn/httpx/python-multipart.

## Where To Look

- `server.py` — All API surface. Start here for any endpoint, VAD param, or response-format change.
- `scripts/start-api` — Process lifecycle, whisper-server flags (`--convert`, `--vad-model`).
- `Dockerfile` — Build order, system deps, Vulkan ICD path, VAD model location.
- `Dockerfile.llama` — llama.cpp build (Vulkan), binary symlinks.
- `docker-compose.yml` — Runtime env vars, volumes, device passthrough, service topology.

## Architectural Invariants

- **whisper-api: single container, two processes.** whisper-server (internal 127.0.0.1:8080) + uvicorn proxy (exposed 0.0.0.0:8001). Never split whisper-server and uvicorn into separate services — confirmed 130 MiB RAM vs 329 MiB for two containers.
- **llama-llm: separate container, internal-only.** No `ports:` mapping — reachable only inside Docker Compose network as `http://llama-llm:8080`. Never expose to host.
- **Proxy owns no model logic.** `server.py` only translates HTTP contracts and forwards to whisper-server `POST /inference` and llama-server `POST /v1/chat/completions`. No inference code in Python.
- **LLM failure never breaks dictation.** `/asr/prompt/raw` falls back to raw ASR text on any LLM error (unreachable, timeout, empty response). Dictation always works.
- **Model files are NOT in the image.** They live in `./models/` (mounted volume). `prepare-model` generates whisper models idempotently. Gemma model is pre-downloaded.
- **Vulkan only.** No ROCm/HIP, no CUDA, no `--gpus all`. GPU access via `/dev/dri` device passthrough. VK_ICD_FILENAMES must point to `radeon_icd.json` (not `radeon_icd.x86_64.json` on Ubuntu 24.04).
- **VAD is opt-in per-request.** Model loads at startup (`--vad-model` flag), but VAD only runs when client sends `vad=true` (form field or `X-VAD` header).
- **API bound to localhost only.** `127.0.0.1:8001` on host — no external exposure. This is a dictation backend for local agents, not a public service.
- **Q5_K is the default quant.** Benchmarked 35% faster RTF (0.059 vs 0.091) than Q5_0 with same quality.

## Key Subsystems

### API Proxy (`server.py`)

- Endpoints: `GET /health`, `GET /health/upstream`, `GET /health/llm`, `POST /asr`, `POST /asr/raw`, `POST /asr/prompt/raw`, `GET /v1/models`, `POST /v1/audio/transcriptions`
- VAD params: `vad`, `vad_threshold`, `vad_min_silence_duration_ms` — form fields for `/asr`+`/v1`, headers (`X-VAD*`) for `/asr/raw`+`/asr/prompt/raw`
- OpenAI error envelope on `/v1/*` (status, error.type, error.message, error.code)
- `_proxy_inference()` is the single chokepoint — all transcription endpoints funnel through it to whisper-server
- `_transcribe_raw_pcm()` is the shared helper for `/asr/raw` and `/asr/prompt/raw` — identical PCM contract, size check, WAV conversion, VAD forwarding
- `_normalize_prompt_with_llm()` post-processes ASR text via llama-server; never raises, always returns `(text, ok, error)` tuple
- When changing: ensure VAD params forwarded on all transcription endpoints; verify smoke tests pass

### whisper-server (internal)

- Binary: `whisper-server` (whisper.cpp v1.9.1), symlinked to `/usr/local/bin/`
- Flags: `--host 127.0.0.1 --port 8080 -m <model> -l ru -t <threads> --convert --tmp-dir /tmp --vad-model <vad>`
- `--convert` enables ffmpeg transcoding of any audio format → 16kHz WAV internally
- API: `GET /health`, `POST /inference` (multipart, field `file`)

### llama-server (internal, `llama-llm` container)

- Binary: `llama-server` (llama.cpp, latest master), symlinked to `/usr/local/bin/`
- Flags: `--model /models/gemma-3-1B-it-QAT-Q4_0.gguf --host 0.0.0.0 --port 8080 --ctx-size 4096 --n-gpu-layers 99 --threads 8`
- API: `GET /health` (200=ready, 503=loading), `POST /v1/chat/completions` (OpenAI-compatible)
- Internal-only: no `ports:` mapping, reachable as `http://llama-llm:8080` inside Compose network

### LLM Prompt Normalization

- `/asr/prompt/raw`: ASR → raw Russian transcript → Gemma 3 1B → normalized coding-agent prompt
- System prompt in `_LLM_SYSTEM_PROMPT` constant — normalizes dev terms, paths, commands
- Config via env: `LLM_ENABLED`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_TIMEOUT_SECONDS`, `LLM_TEMPERATURE`, `LLM_TOP_P`, `LLM_MAX_TOKENS`
- Fallback: LLM failure → raw ASR text returned with `normalized: false` + `llm_error`
- `_llm_client`: separate httpx.AsyncClient (not shared with whisper-server client)

### Model Pipeline (`scripts/prepare-model`)

- HuggingFace → PyTorch → GGML F16 → Q5_K quantized
- One-time CPU PyTorch install (conversion only, never used for inference)
- Output: `models/ggml-large-v3-turbo-russian-q5_k.bin` (548 MB)
- Idempotent: skips steps if output exists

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
