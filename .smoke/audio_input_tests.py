"""Run in the serving image; does not initialize the ASR model or GPU."""

import io
import struct
import subprocess
import unittest
import wave
from unittest.mock import patch

import numpy as np
import torch

from audio_input import AudioError, decode_audio
from gigaam.vad_utils import segment_audio_file


def wav_bytes(pcm, rate=16000, channels=1, width=2):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((channels, width, rate, 0, "NONE", "not compressed"))
        w.writeframes(pcm)
    return out.getvalue()


class AudioInputTests(unittest.TestCase):
    def test_s16_to_float_is_bit_exact(self):
        pcm = np.arange(-32768, 32768, dtype="<i2").tobytes()
        reference = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "s16le", "-ar", "16000", "-ac", "1",
             "-i", "pipe:0", "-f", "f32le", "pipe:1"],
            input=pcm, capture_output=True, check=True,
        ).stdout
        with patch("audio_input.subprocess.run") as run:
            self.assertEqual(decode_audio(pcm, (16000, 1)).numpy().tobytes(), reference)
            self.assertEqual(decode_audio(wav_bytes(pcm)).numpy().tobytes(), reference)
            self.assertEqual(decode_audio(b"", (16000, 1)).numel(), 0)
        run.assert_not_called()

    def test_accepts_wav_info_metadata(self):
        pcm = b"\x00\x80\xff\x7f"
        wav = wav_bytes(pcm)
        meta = b"LIST" + struct.pack("<I", 4) + b"INFO"
        wav = wav[:4] + struct.pack("<I", len(wav) + len(meta) - 8) + wav[8:36] + meta + wav[36:]
        with patch("audio_input.subprocess.run") as run:
            self.assertEqual(decode_audio(wav).numel(), 2)
        run.assert_not_called()

    def test_fallback_invokes_ffmpeg_once(self):
        pcm = bytes(4410 * 4)
        stereo = wav_bytes(pcm, rate=44100, channels=2)
        for data, fmt in ((stereo, None), (pcm, (44100, 2)), (b"\1\0\2", (16000, 1))):
            with self.subTest(fmt=fmt), patch("audio_input.subprocess.run", wraps=subprocess.run) as run:
                self.assertGreater(decode_audio(data, fmt).numel(), 0)
                self.assertEqual(run.call_count, 1)

    def test_truncated_wav_follows_ffmpeg(self):
        truncated = wav_bytes(bytes(1024))[:-16]
        with patch("audio_input.subprocess.run", wraps=subprocess.run) as run:
            self.assertEqual(decode_audio(truncated).numel(), 504)
            self.assertEqual(run.call_count, 1)

    def test_error_statuses(self):
        for data, fmt, status in ((b"invalid", None, 500), (bytes(512), (-1, 1), 400)):
            with self.subTest(fmt=fmt), self.assertRaises(AudioError) as err:
                decode_audio(data, fmt)
            self.assertEqual(err.exception.status, status)

    def test_segmenter_uses_provided_waveform(self):
        waveform = torch.zeros(16000)
        with patch("gigaam.vad_utils.load_audio") as load:
            chunks, bounds = segment_audio_file(
                None, 16000, waveform=waveform, vad=lambda audio: np.ones(25),
            )
        load.assert_not_called()
        self.assertEqual(bounds, [(0, 1)])
        self.assertTrue(torch.equal(chunks[0], waveform))


if __name__ == "__main__":
    unittest.main()
