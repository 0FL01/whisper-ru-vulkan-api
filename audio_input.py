"""Decode request audio once to GigaAM's 16 kHz mono float32 waveform."""

import logging
import struct
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
import torch
from gigaam.preprocess import SAMPLE_RATE

logger = logging.getLogger(__name__)


class AudioError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _wav_pcm(data):
    """Return samples only for a complete, unambiguous PCM16 mono RIFF/WAVE."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    if struct.unpack_from("<I", data, 4)[0] + 8 != len(data):
        return None

    offset = 12
    found_format = False
    samples = None
    pcm_format = (1, 1, SAMPLE_RATE, SAMPLE_RATE * 2, 2, 16)
    while offset + 8 <= len(data):
        tag, size = struct.unpack_from("<4sI", data, offset)
        start = offset + 8
        end = start + size
        offset = end + (size & 1)
        if offset > len(data):
            return None
        if tag == b"fmt ":
            if found_format or size != 16 or struct.unpack_from("<HHIIHH", data, start) != pcm_format:
                return None
            found_format = True
        elif tag == b"data":
            if not found_format or samples is not None or size & 1:
                return None
            samples = memoryview(data)[start:end]
        elif tag == b"LIST" and size >= 4 and data[start:start + 4] == b"INFO":
            continue  # FFmpeg WAV output commonly carries this metadata.
        elif tag not in (b"JUNK", b"PAD "):
            return None  # Let FFmpeg handle other WAVE variants and metadata.
    return samples if offset == len(data) and samples is not None and len(samples) else None


def _ffmpeg_pcm(data, pcm):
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
            return wav.readframes(wav.getnframes())


def decode_audio(data, pcm=None):
    if pcm == (SAMPLE_RATE, 1) and len(data) % 2 == 0:
        samples = data
    elif pcm is None:
        samples = _wav_pcm(data)
    else:
        samples = None
    if samples is None:
        samples = _ffmpeg_pcm(data, pcm)

    # Identical conversion to FFmpeg pcm_s16le -> pcm_f32le, without a second process.
    waveform = np.frombuffer(samples, dtype="<i2").astype(np.float32)
    waveform *= np.float32(1 / 32768)
    return torch.from_numpy(waveform)
