#!/usr/bin/env python3
"""OpenAI and Nemotron-compatible transcription API for GigaAM Multilingual-v2."""

import asyncio
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import partial

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

from audio_input import AudioError
from inference import Recognizer

# A wire-level ID, not a backend selector: existing clients hardcode it.
OPENAI_MODEL_ID = os.getenv("OPENAI_MODEL_ID", "whisper-large-v3-turbo-russian")
MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "100"))
MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024

logger = logging.getLogger("gigaam-api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app):
    app.state.recognizer = Recognizer()
    # A timeout or cancelled request cannot let the next call use a session
    # while its previous invocation is still running.
    with ThreadPoolExecutor(max_workers=1) as executor:
        app.state.inference_executor = executor
        yield


app = FastAPI(title="GigaAM Multilingual-v2 API", version="1.0.0", lifespan=lifespan)


class OpenAIAPIError(Exception):
    def __init__(self, status_code, message, *, type="invalid_request_error", param=None, code=None):
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.type = type
        self.param = param
        self.code = code


@app.exception_handler(OpenAIAPIError)
async def _openai_error_handler(_req: Request, exc: OpenAIAPIError) -> JSONResponse:
    error = {"message": exc.message, "type": exc.type}
    if exc.param is not None:
        error["param"] = exc.param
    if exc.code is not None:
        error["code"] = exc.code
    return JSONResponse(status_code=exc.status_code, content={"error": error})


async def _transcribe(data, *, openai=False, pcm=None, **vad_options):
    error = OpenAIAPIError if openai else HTTPException
    if len(data) > MAX_FILE_BYTES:
        subject = "Payload" if pcm is not None else "File"
        raise error(413, f"{subject} too large (max {MAX_FILE_MB}MB)")
    try:
        worker = asyncio.get_running_loop().run_in_executor(
            app.state.inference_executor,
            partial(app.state.recognizer.transcribe, data, pcm=pcm, **vad_options),
        )
        duration, segments = await asyncio.wait_for(worker, timeout=300)
    except TimeoutError as exc:
        if openai:
            raise OpenAIAPIError(504, "Inference timeout", type="server_error") from exc
        raise HTTPException(504, "Inference timeout") from exc
    except AudioError as exc:
        raise error(exc.status, str(exc)) from exc
    except Exception as exc:
        logger.exception("Inference failed")
        raise error(500, "Inference failed.") from exc
    return duration, {"text": " ".join(s["text"] for s in segments), "segments": segments}


@app.get("/health")
async def health():
    return {"status": "ok", "proxy": "whisper-api", "upstream": "in-process"}


@app.get("/health/upstream")
async def health_upstream():
    # Lifespan must initialize and warm the GPU session before serving HTTP.
    return {"status": "ok"}


@app.post("/asr")
async def asr(
    file: UploadFile = File(...),
    vad: bool = Form(True),
    vad_threshold: float | None = Form(None),
    vad_min_silence_duration_ms: int | None = Form(None),
    vad_min_speech_duration_ms: int | None = Form(None),
    vad_speech_pad_ms: int | None = Form(None),
):
    _, result = await _transcribe(
        await file.read(MAX_FILE_BYTES + 1), vad=vad, vad_threshold=vad_threshold,
        vad_min_silence_duration_ms=vad_min_silence_duration_ms,
        vad_min_speech_duration_ms=vad_min_speech_duration_ms,
        vad_speech_pad_ms=vad_speech_pad_ms,
    )
    return result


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
    # As before, the raw payload is always s16le; X-Sample-Width is accepted
    # for compatibility but does not select a different sample format.
    data = bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(413, f"Payload too large (max {MAX_FILE_MB}MB)")
    _, result = await _transcribe(
        data, pcm=(x_sample_rate, x_channels), vad=x_vad, vad_threshold=x_vad_threshold,
        vad_min_silence_duration_ms=x_vad_min_silence_ms,
        vad_min_speech_duration_ms=x_vad_min_speech_ms,
        vad_speech_pad_ms=x_vad_speech_pad_ms,
    )
    return result


@app.get("/v1/models")
async def openai_models():
    return {"object": "list", "data": [
        {"id": OPENAI_MODEL_ID, "object": "model", "created": 0, "owned_by": "whisper-ru"}
    ]}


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
    if file is None:
        raise OpenAIAPIError(400, "Missing required multipart field 'file'.",
                             param="file", code="missing_file")
    if model is not None and model != OPENAI_MODEL_ID:
        raise OpenAIAPIError(400, f"Model '{model}' is not available. Allowed: {[OPENAI_MODEL_ID]}.",
                             param="model", code="model_not_found")
    if response_format not in ("json", "verbose_json", "text"):
        raise OpenAIAPIError(
            400, f"Unsupported response_format: '{response_format}'. Supported: json, verbose_json, text.",
            param="response_format", code="unsupported_response_format",
        )
    duration, result = await _transcribe(
        await file.read(MAX_FILE_BYTES + 1), openai=True, language=language, vad=vad, vad_threshold=vad_threshold,
        vad_min_silence_duration_ms=vad_min_silence_duration_ms,
        vad_min_speech_duration_ms=vad_min_speech_duration_ms,
        vad_speech_pad_ms=vad_speech_pad_ms,
    )
    if response_format == "text":
        return PlainTextResponse(result["text"])
    if response_format == "verbose_json":
        return {
            "task": "transcribe", "language": "english" if language in ("en", "english") else "russian",
            "duration": duration, "text": result["text"],
            "segments": [
                # Keep numeric types for legacy clients. These sentinels lie
                # outside the range of real log-probabilities/probabilities.
                {"id": i, **s, "tokens": [], "words": [], "temperature": 0.0,
                 "avg_logprob": 1.0, "no_speech_prob": -1.0}
                for i, s in enumerate(result["segments"])
            ],
        }
    return {"text": result["text"]}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("PROXY_HOST", "0.0.0.0"), port=int(os.getenv("PROXY_PORT", "8001")))
