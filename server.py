#!/usr/bin/env python3
"""Whisper-ru OpenAI-compatible API proxy.

Thin FastAPI layer that adds OpenAI-compatible endpoints (``/v1/*``) and the
Nemotron-style ``/asr`` surface on top of the whisper.cpp native server
(``whisper-server``) running internally.

The proxy owns zero model logic. It translates HTTP contracts and forwards
audio to the whisper-server binary's ``POST /inference`` endpoint, which
handles all format conversion (via ``--convert``) and GPU inference.

Endpoints:
  GET  /health                              — readiness (proxied)
  GET  /health/upstream                     — whisper-server health
  POST /asr                                 — multipart audio → {text, segments}
  POST /asr/raw                             — raw PCM body + X-* headers → {text, segments}
  GET  /v1/models                           — OpenAI model list
  POST /v1/audio/transcriptions             — OpenAI-compatible transcription
"""

import asyncio
import io
import logging
import os
import subprocess
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

# ─── Configuration ────────────────────────────────────────────────────
WHISPER_SERVER_URL = os.getenv("WHISPER_SERVER_URL", "http://127.0.0.1:8080")
OPENAI_MODEL_ID = os.getenv("OPENAI_MODEL_ID", "whisper-large-v3-turbo-russian")
MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "100"))
MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024
PROXY_HOST = os.getenv("PROXY_HOST", "0.0.0.0")
PROXY_PORT = int(os.getenv("PROXY_PORT", "8001"))
DEFAULT_LANGUAGE = os.getenv("DEFAULT_LANGUAGE", "ru")

ALLOWED_MODEL_IDS: frozenset[str] = frozenset({OPENAI_MODEL_ID})

logger = logging.getLogger("whisper-api")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

# ─── HTTP clients (shared, connection-pooled) ─────────────────────────
_client: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _client
    _client = httpx.AsyncClient(
        base_url=WHISPER_SERVER_URL,
        timeout=httpx.Timeout(connect=5.0, read=300.0, write=10.0, pool=5.0),
        limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
    )
    logger.info("Proxy started → %s", WHISPER_SERVER_URL)

    yield

    await _client.aclose()
    _client = None


app = FastAPI(title="Whisper-ru API", version="1.0.0", lifespan=lifespan)


# ─── Helpers ───────────────────────────────────────────────────────────
def _client_or_die() -> httpx.AsyncClient:
    if _client is None:
        raise HTTPException(503, "Proxy not initialized")
    return _client


class OpenAIAPIError(Exception):
    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        type: str = "invalid_request_error",
        param: str | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.type = type
        self.param = param
        self.code = code


@app.exception_handler(OpenAIAPIError)
async def _openai_error_handler(_req: Request, exc: OpenAIAPIError) -> JSONResponse:
    body: dict = {"error": {"message": exc.message, "type": exc.type}}
    if exc.param is not None:
        body["error"]["param"] = exc.param
    if exc.code is not None:
        body["error"]["code"] = exc.code
    return JSONResponse(status_code=exc.status_code, content=body)


async def _proxy_inference(
    file_bytes: bytes,
    filename: str,
    *,
    response_format: str = "verbose_json",
    language: str = DEFAULT_LANGUAGE,
    temperature: float = 0.0,
    vad: bool = True,
    vad_threshold: float | None = None,
    vad_min_silence_duration_ms: int | None = None,
    vad_min_speech_duration_ms: int | None = None,
    vad_max_speech_duration_s: float | None = None,
    vad_speech_pad_ms: int | None = None,
) -> httpx.Response:
    """Forward audio to whisper-server /inference and return the raw response."""
    client = _client_or_die()

    data: dict[str, str] = {
        "response_format": response_format,
        "language": language,
        "temperature": str(temperature),
    }

    # VAD is an explicit proxy-owned contract: default-on for non-speech
    # filtering, request-level opt-out with vad=false.
    data["vad"] = "true" if vad else "false"
    if vad:
        if response_format == "verbose_json":
            # whisper-server tries to derive language probabilities for
            # verbose_json even when VAD leaves zero speech samples, which
            # returns 500. The proxy already sends an explicit language, so do
            # not request unstable auto-detect metadata on VAD-filtered audio.
            data["no_language_probabilities"] = "true"
        if vad_threshold is not None:
            data["vad_threshold"] = str(vad_threshold)
        if vad_min_silence_duration_ms is not None:
            data["vad_min_silence_duration_ms"] = str(vad_min_silence_duration_ms)
        if vad_min_speech_duration_ms is not None:
            data["vad_min_speech_duration_ms"] = str(vad_min_speech_duration_ms)
        if vad_max_speech_duration_s is not None:
            data["vad_max_speech_duration_s"] = str(vad_max_speech_duration_s)
        if vad_speech_pad_ms is not None:
            data["vad_speech_pad_ms"] = str(vad_speech_pad_ms)

    resp = await client.post(
        "/inference",
        files={"file": (filename, file_bytes, "application/octet-stream")},
        data=data,
    )
    return resp


def _pcm_to_wav_bytes(
    pcm_data: bytes,
    sample_rate: int,
    channels: int,
    sample_width: int,
) -> bytes:
    """Wrap raw PCM bytes in a WAV container (header + data).

    Uses ffmpeg for maximum format compatibility — avoids needing the `wave`
    module and handles edge cases (e.g., alignment, large files).
    """
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=True) as raw_f:
        raw_f.write(pcm_data)
        raw_f.flush()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as wav_f:
            proc = subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "s16le",
                    "-ar", str(sample_rate),
                    "-ac", str(channels),
                    "-i", raw_f.name,
                    "-c:a", "pcm_s16le",
                    "-f", "wav",
                    wav_f.name,
                ],
                capture_output=True,
            )
            if proc.returncode != 0:
                msg = proc.stderr.decode(errors="replace").strip()
                raise HTTPException(400, f"ffmpeg PCM→WAV failed: {msg or 'unknown error'}")
            return Path(wav_f.name).read_bytes()


# ─── Health ────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    """Proxy health: returns OK if this proxy is up. For upstream health,
    check the whisper-server directly."""
    return {"status": "ok", "proxy": "whisper-api", "upstream": WHISPER_SERVER_URL}


@app.get("/health/upstream")
async def health_upstream():
    """Check whisper-server readiness."""
    client = _client_or_die()
    try:
        resp = await client.get("/health")
        return resp.json()
    except httpx.ConnectError:
        raise HTTPException(502, "Upstream whisper-server unreachable")
    except httpx.TimeoutException:
        raise HTTPException(504, "Upstream whisper-server timeout")


# ─── /asr endpoints (Nemotron-compatible) ─────────────────────────────
@app.post("/asr")
async def asr(
    file: UploadFile = File(...),
    vad: bool = Form(True),
    vad_threshold: float | None = Form(None),
    vad_min_silence_duration_ms: int | None = Form(None),
    vad_min_speech_duration_ms: int | None = Form(None),
    vad_speech_pad_ms: int | None = Form(None),
):
    """Recognize speech from uploaded audio (any ffmpeg-decodable format).

    VAD is enabled by default; pass vad=false to run raw Whisper decoding.
    Returns: {"text": "...", "segments": [{start, end, text}]}
    """
    data = await file.read()
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(413, f"File too large (max {MAX_FILE_MB}MB)")

    resp = await _proxy_inference(
        data, file.filename or "audio",
        response_format="verbose_json",
        vad=vad,
        vad_threshold=vad_threshold,
        vad_min_silence_duration_ms=vad_min_silence_duration_ms,
        vad_min_speech_duration_ms=vad_min_speech_duration_ms,
        vad_speech_pad_ms=vad_speech_pad_ms,
    )

    if resp.status_code != 200:
        raise HTTPException(resp.status_code, resp.text)

    raw = resp.json()
    # Map whisper-server verbose_json → asr format
    return {
        "text": raw.get("text", ""),
        "segments": [
            {"start": s["start"], "end": s["end"], "text": s["text"]}
            for s in raw.get("segments", [])
        ],
    }


async def _transcribe_raw_pcm(
    pcm_data: bytes,
    sample_rate: int,
    channels: int,
    sample_width: int,
    *,
    vad: bool = True,
    vad_threshold: float | None = None,
    vad_min_silence_ms: int | None = None,
    vad_min_speech_ms: int | None = None,
    vad_speech_pad_ms: int | None = None,
) -> dict:
    """Transcribe raw PCM bytes via whisper-server.

    Keeps the raw PCM contract, size check, WAV conversion, VAD forwarding,
    and response mapping in one place.

    Returns: ``{"text": "...", "segments": [{start, end, text}]}``
    """
    if len(pcm_data) > MAX_FILE_BYTES:
        raise HTTPException(413, f"Payload too large (max {MAX_FILE_MB}MB)")

    wav_bytes = _pcm_to_wav_bytes(pcm_data, sample_rate, channels, sample_width)

    resp = await _proxy_inference(
        wav_bytes, "audio.wav",
        response_format="verbose_json",
        vad=vad,
        vad_threshold=vad_threshold,
        vad_min_silence_duration_ms=vad_min_silence_ms,
        vad_min_speech_duration_ms=vad_min_speech_ms,
        vad_speech_pad_ms=vad_speech_pad_ms,
    )

    if resp.status_code != 200:
        raise HTTPException(resp.status_code, resp.text)

    raw = resp.json()
    return {
        "text": raw.get("text", ""),
        "segments": [
            {"start": s["start"], "end": s["end"], "text": s["text"]}
            for s in raw.get("segments", [])
        ],
    }


@app.post("/asr/raw")
async def asr_raw(
    request: Request,
    x_sample_rate: int = Header(16000, alias="X-Sample-Rate"),
    x_channels: int = Header(1, alias="X-Channels"),
    x_sample_width: int = Header(2, alias="X-Sample-Width"),
    x_vad: bool = Header(True, alias="X-VAD"),
    x_vad_threshold: float | None = Header(None, alias="X-VAD-Threshold"),
    x_vad_min_silence_ms: int | None = Header(None, alias="X-VAD-Min-Silence-MS"),
    x_vad_min_speech_ms: int | None = Header(None, alias="X-VAD-Min-Speech-MS"),
    x_vad_speech_pad_ms: int | None = Header(None, alias="X-VAD-Speech-Pad-MS"),
):
    """Recognize speech from raw PCM bytes.

    Headers: X-Sample-Rate, X-Channels, X-Sample-Width (required),
             X-VAD=false disables default VAD; X-VAD-* tunes segmentation.
    Returns: {"text": "...", "segments": [{start, end, text}]}
    """
    pcm_data = await request.body()
    return await _transcribe_raw_pcm(
        pcm_data, x_sample_rate, x_channels, x_sample_width,
        vad=x_vad,
        vad_threshold=x_vad_threshold,
        vad_min_silence_ms=x_vad_min_silence_ms,
        vad_min_speech_ms=x_vad_min_speech_ms,
        vad_speech_pad_ms=x_vad_speech_pad_ms,
    )

# ─── OpenAI-compatible endpoints ──────────────────────────────────────
@app.get("/v1/models")
async def openai_models():
    return {
        "object": "list",
        "data": [
            {
                "id": OPENAI_MODEL_ID,
                "object": "model",
                "created": 0,
                "owned_by": "whisper-ru",
            }
        ],
    }


@app.post("/v1/audio/transcriptions")
async def openai_transcriptions(
    file: UploadFile | None = File(None),
    model: str | None = Form(None),
    response_format: str = Form("json"),
    language: str = Form("ru"),
    vad: bool = Form(True),
    vad_threshold: float | None = Form(None),
    vad_min_silence_duration_ms: int | None = Form(None),
    vad_min_speech_duration_ms: int | None = Form(None),
    vad_speech_pad_ms: int | None = Form(None),
):
    """OpenAI-compatible transcription endpoint.

    response_format: json → {"text":"..."}, verbose_json → {"text":"...", "segments":[...]},
                     text → plain text body.
    VAD is a non-standard extension and is enabled by default; pass vad=false
    to run raw Whisper decoding.
    """
    if file is None:
        raise OpenAIAPIError(
            400,
            "Missing required multipart field 'file'.",
            param="file", code="missing_file",
        )
    if model is not None and model not in ALLOWED_MODEL_IDS:
        raise OpenAIAPIError(
            400,
            f"Model '{model}' is not available. Allowed: {list(ALLOWED_MODEL_IDS)}.",
            param="model", code="model_not_found",
        )
    if response_format not in ("json", "verbose_json", "text"):
        raise OpenAIAPIError(
            400,
            f"Unsupported response_format: '{response_format}'. Supported: json, verbose_json, text.",
            param="response_format", code="unsupported_response_format",
        )

    data = await file.read()
    if len(data) > MAX_FILE_BYTES:
        raise OpenAIAPIError(413, f"File too large (max {MAX_FILE_MB}MB)")

    try:
        resp = await _proxy_inference(
            data,
            file.filename or "audio",
            response_format=response_format,
            language=language,
            vad=vad,
            vad_threshold=vad_threshold,
            vad_min_silence_duration_ms=vad_min_silence_duration_ms,
            vad_min_speech_duration_ms=vad_min_speech_duration_ms,
            vad_speech_pad_ms=vad_speech_pad_ms,
        )
    except httpx.ConnectError:
        raise OpenAIAPIError(502, "Upstream whisper-server unreachable", type="server_error")
    except httpx.TimeoutException:
        raise OpenAIAPIError(504, "Upstream whisper-server timeout", type="server_error")

    if resp.status_code != 200:
        raise OpenAIAPIError(resp.status_code, resp.text)

    if response_format == "text":
        # whisper-server returns plain text for text format
        return PlainTextResponse(resp.text)

    raw = resp.json()

    if response_format == "verbose_json":
        return raw  # whisper-server verbose_json is already OpenAI-compatible

    # json: {"text": "..."}
    return {"text": raw.get("text", "")}


# ─── Run ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=PROXY_HOST, port=PROXY_PORT)
