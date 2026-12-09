#!/usr/bin/env python3
"""OpenAI and Nemotron-compatible transcription API for GigaAM Multilingual-v2."""

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

from audio_input import AudioError, SAMPLE_RATE, decode_audio
from vocabulary import Vocabulary

# A wire-level ID, not a backend selector: existing clients hardcode it.
OPENAI_MODEL_ID = os.getenv("OPENAI_MODEL_ID", "whisper-large-v3-turbo-russian")
MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "100"))
MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024

MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models/gigaam-cpu-optimized"))
ORT_LIBRARY = Path(os.getenv("ORT_LIBRARY", "/opt/ort/libonnxruntime.so.1.32.0"))

logger = logging.getLogger("gigaam-api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app):
    marker = MODEL_DIR / "cpu_optimized"
    if not marker.is_file() or marker.read_text().strip() != "onnxruntime=1.32.0":
        raise RuntimeError(f"Missing CPU-optimized model in {MODEL_DIR}; run prepare-model")
    for name in ("rnnt_encoder.onnx", "encoder.data", "rnnt_advance.onnx", "vad.onnx",
                 "rnnt_e2e_tokenizer.model", "revision", "encoder_precision"):
        if not (MODEL_DIR / name).is_file():
            raise RuntimeError(f"Missing {name} in {MODEL_DIR}; run prepare-model")
    if not ORT_LIBRARY.is_file():
        raise RuntimeError(f"Missing native ORT library: {ORT_LIBRARY}")
    app.state.vocabulary = Vocabulary(os.getenv("VOCABULARY_PATH", Path(__file__).with_name("vocabulary.json")))
    app.state.inference_lock = asyncio.Lock()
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


async def _recognize(data, pcm, *, language=None, vad=True, **options):
    # Hold the slot until the child is reaped, including timeout/cancellation.
    async with app.state.inference_lock:
        samples = await asyncio.to_thread(decode_audio, data, pcm)
        duration = len(samples) / (2 * SAMPLE_RATE)
        if not samples:
            return duration, []
        tag = {"english": "en", "en": "en", "auto": "auto"}.get((language or "").strip().lower(), "ru-en")
        cmd = ["asr-once", MODEL_DIR, ORT_LIBRARY, "-", "--preoptimized", "--language", tag]
        if not vad:
            cmd.append("--no-vad")
        for name, flag in (("vad_threshold", "--threshold"), ("vad_min_silence_duration_ms", "--silence-ms"),
                           ("vad_min_speech_duration_ms", "--speech-ms"), ("vad_speech_pad_ms", "--pad-ms")):
            if options.get(name) is not None:
                cmd.extend((flag, str(options[name])))
        # Shield spawn so cancellation cannot lose the handle to a just-started child.
        spawn = asyncio.create_task(asyncio.create_subprocess_exec(
            *cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        ))
        communicate = None
        try:
            proc = await asyncio.shield(spawn)
            communicate = asyncio.create_task(proc.communicate(samples))
            stdout, stderr = await asyncio.shield(communicate)
        except asyncio.CancelledError:
            proc = await spawn
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
            if communicate is None:
                await proc.communicate()
            else:
                await communicate
            raise
        if proc.returncode:
            raise RuntimeError(f"asr-once exited {proc.returncode}: {stderr.decode(errors='replace')}")
        segments = json.loads(stdout)
        for segment in segments:
            segment["start"] = round(segment["start"], 3)
            segment["end"] = round(segment["end"], 3)
            segment["text"] = app.state.vocabulary.normalize(segment["text"])
        return duration, segments


async def _disconnected(request):
    while (await request.receive())["type"] != "http.disconnect":
        pass


async def _until_disconnect(request, work):
    task = asyncio.create_task(work)
    disconnected = asyncio.create_task(_disconnected(request))
    try:
        await asyncio.wait((task, disconnected), return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            return task.result()
        raise HTTPException(499, "Client disconnected.")
    finally:
        for pending in (task, disconnected):
            pending.cancel()
        await asyncio.gather(task, disconnected, return_exceptions=True)


async def _transcribe(request, data, *, openai=False, pcm=None, **vad_options):
    error = OpenAIAPIError if openai else HTTPException
    if len(data) > MAX_FILE_BYTES:
        subject = "Payload" if pcm is not None else "File"
        raise error(413, f"{subject} too large (max {MAX_FILE_MB}MB)")
    try:
        async with asyncio.timeout(300):
            duration, segments = await _until_disconnect(request, _recognize(data, pcm, **vad_options))
    except HTTPException:
        raise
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
    # Report gateway readiness without loading or keeping a model resident.
    return {"status": "ok"}


@app.post("/asr")
async def asr(
    request: Request,
    file: UploadFile = File(...),
    vad: bool = Form(True),
    vad_threshold: float | None = Form(None),
    vad_min_silence_duration_ms: int | None = Form(None),
    vad_min_speech_duration_ms: int | None = Form(None),
    vad_speech_pad_ms: int | None = Form(None),
):
    _, result = await _transcribe(
        request, await file.read(MAX_FILE_BYTES + 1), vad=vad, vad_threshold=vad_threshold,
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
        request, data, pcm=(x_sample_rate, x_channels), vad=x_vad, vad_threshold=x_vad_threshold,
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
    request: Request,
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
        request, await file.read(MAX_FILE_BYTES + 1), openai=True, language=language, vad=vad, vad_threshold=vad_threshold,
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
