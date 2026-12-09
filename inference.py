"""In-process GigaAM full-context inference and audio normalization."""

import json
import logging
import os
import subprocess
import tempfile
import wave
from pathlib import Path

import hydra
import numpy as np
import onnxruntime as ort
import onnxruntime_ep_webgpu as webgpu
import torch
from gigaam.onnx_utils import infer_onnx, load_onnx
from gigaam.preprocess import SAMPLE_RATE, load_audio
from gigaam.vad_utils import segment_audio_file

from vocabulary import Vocabulary

logger = logging.getLogger(__name__)
MAX_SEGMENT_SECONDS = 30


class AudioError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class Recognizer:
    def __init__(self):
        threads = int(os.getenv("THREADS", "4"))
        torch.set_num_threads(threads)
        model_dir = Path(os.getenv("MODEL_DIR", "/models/gigaam-multilingual-v2-rnnt-int8-a4"))
        if not (model_dir / "revision").is_file():
            raise RuntimeError(f"Model not prepared in {model_dir}; run prepare-model")
        marker = model_dir / "encoder_precision"
        precision = marker.read_text().strip() if marker.is_file() else "fp16"
        if precision not in ("fp16", "int8"):
            raise RuntimeError(f"Unsupported encoder precision: {precision}")
        ort.register_execution_provider_library("webgpu", webgpu.get_library_path())
        device = next((d for d in ort.get_ep_devices() if d.ep_name == webgpu.get_ep_name()), None)
        if device is None:
            raise RuntimeError("Native WebGPU EP found no compatible device")

        def create_session(path):
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            options.log_severity_level = 3  # do not emit one warning per CPU shape op
            if path.name == "rnnt_encoder.onnx":
                options.add_provider_for_devices([device], {"adapterIndex": "0"})
                options.enable_profiling = True
                options.profile_file_prefix = str(Path(profile_dir) / "encoder")
                session = ort.InferenceSession(str(path), sess_options=options)
                if session.get_providers()[0] != device.ep_name:
                    raise RuntimeError(f"Encoder did not activate {device.ep_name}")
                session.disable_fallback()
                return session
            # One CPU graph handles the whole autoregressive loop, avoiding
            # repeated GPU dispatches and CPU↔GPU transfers for each symbol.
            return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])

        with tempfile.TemporaryDirectory() as profile_dir:
            self.sessions, self.config = load_onnx(model_dir, "rnnt", session_factory=create_session)
            self.preprocessor = hydra.utils.instantiate(self.config.preprocessor)
            self._warm_encoder(device.ep_name, precision)
        self.vad_sessions, self.vad_config = load_onnx(model_dir, "vad", session_factory=create_session)
        self.vad_preprocessor = hydra.utils.instantiate(self.vad_config.preprocessor)
        self.vocabulary = Vocabulary(os.getenv("VOCABULARY_PATH", Path(__file__).with_name("vocabulary.json")))

    def _warm_encoder(self, provider, precision):
        self._decode([torch.zeros(SAMPLE_RATE)])
        path = Path(self.sessions["encoder"].end_profiling())
        ops = {}
        for event in json.loads(path.read_text()):
            args = event.get("args", {})
            if event.get("cat") == "Node" and "provider" in args:
                key = (args["provider"], args["op_name"])
                ops[key] = ops.get(key, 0) + 1
        gpu_compute = sum(count for (ep, op), count in ops.items() if ep == provider and op in {
            "MatMul", "MatMulNBits", "Gemm", "Attention", "MultiHeadAttention", "FusedMatMul", "Conv",
        })
        if not gpu_compute:
            raise RuntimeError(f"No encoder compute executed with {provider}")
        quant_kernels = ops.get((provider, "MatMulNBits"), 0)
        off_gpu = sum(count for (ep, op), count in ops.items() if op == "MatMulNBits" and ep != provider)
        if precision == "int8" and (quant_kernels == 0 or off_gpu):
            raise RuntimeError(f"INT8 encoder requires GPU MatMulNBits; GPU={quant_kernels}, other={off_gpu}")
        logger.info(
            "Encoder warmup (%s): %s executed %d compute kernels (%d MatMulNBits); RNN-T advance and VAD on CPU",
            precision, provider, gpu_compute, quant_kernels,
        )
        if output := os.getenv("WEBGPU_PROFILE"):
            Path(output).write_bytes(path.read_bytes())

    @torch.inference_mode()
    def _decode(self, chunks, language=None):
        if self.config.get("language_conditioning"):
            language = {"english": "en", "en": "en", "auto": "auto"}.get(
                (language or "").strip().lower(), "ru-en",
            )
        else:
            language = None  # optional local rollback to the old v4 artifact
        return infer_onnx(
            chunks, self.config, self.sessions, preprocessor=self.preprocessor,
            batch_size=1, progress=False, streaming=False, language=language,
        )["e2e"]

    def _vad(self, audio):
        return infer_onnx(
            [audio], self.vad_config, self.vad_sessions,
            preprocessor=self.vad_preprocessor, batch_size=1, progress=False,
        )[0]

    def transcribe(
        self, data, *, pcm=None, language=None, vad=True, vad_threshold=None,
        vad_min_silence_duration_ms=None, vad_min_speech_duration_ms=None,
        vad_speech_pad_ms=None,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input"
            target = Path(tmp) / "audio.wav"
            source.write_bytes(data)  # seekable input for MP4 and other containers
            flags = []
            if pcm is not None:
                rate, channels = pcm
                flags = ["-f", "s16le", "-ar", str(rate), "-ac", str(channels)]
            proc = subprocess.run(
                ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", *flags,
                 "-i", str(source), "-vn", "-ar", str(SAMPLE_RATE), "-ac", "1",
                 "-c:a", "pcm_s16le", str(target)], capture_output=True,
            )
            if proc.returncode != 0:
                detail = proc.stderr.decode(errors="replace").strip()
                logger.warning("Audio conversion failed: %s", detail)
                if pcm is not None:
                    raise AudioError(400, f"ffmpeg PCM→WAV failed: {detail or 'unknown error'}")
                raise AudioError(500, '{"error":"FFmpeg conversion failed."}')

            with wave.open(str(target)) as wav:
                duration = wav.getnframes() / SAMPLE_RATE
            if not duration:
                return duration, []
            if vad:
                threshold = 0.5 if vad_threshold is None else float(np.clip(vad_threshold, 0, 1))
                silence = 100 if vad_min_silence_duration_ms is None else max(0, vad_min_silence_duration_ms)
                speech = 250 if vad_min_speech_duration_ms is None else max(0, vad_min_speech_duration_ms)
                pad = 30 if vad_speech_pad_ms is None else max(0, vad_speech_pad_ms)
                chunks, bounds = segment_audio_file(
                    str(target), SAMPLE_RATE, vad=self._vad,
                    merge_gap=min(1.0, silence / 1000), pad=min(2.0, pad / 1000),
                    threshold=threshold, neg_threshold=max(0.0, threshold - 0.15),
                    min_silence_duration=silence / 1000, min_speech_duration=speech / 1000,
                    strict_limit_duration=MAX_SEGMENT_SECONDS,
                )
            else:
                # Do not filter any audio, but bound full-context attention memory.
                audio = load_audio(str(target))
                limit = MAX_SEGMENT_SECONDS * SAMPLE_RATE
                chunks = audio.split(limit)
                bounds = [(i * limit / SAMPLE_RATE, (i * limit + len(c)) / SAMPLE_RATE)
                          for i, c in enumerate(chunks)]

        chunks = [torch.nn.functional.pad(c, (0, max(0, 320 - len(c)))) for c in chunks]
        texts = self._decode(chunks, language=language) if chunks else []
        return duration, [
            {"start": round(start, 3), "end": round(end, 3), "text": self.vocabulary.normalize(text)}
            for (start, end), text in zip(bounds, texts) if text
        ]
