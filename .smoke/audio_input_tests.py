"""Run in the serving image; does not initialize the ASR model or GPU."""

import io
import struct
import subprocess
import unittest
import wave
from unittest.mock import patch

from audio_input import AudioError, decode_audio


def wav_bytes(pcm, rate=16000, channels=1, width=2):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((channels, width, rate, 0, "NONE", "not compressed"))
        w.writeframes(pcm)
    return out.getvalue()


class AudioInputTests(unittest.TestCase):
    def test_native_formats_preserve_samples(self):
        pcm = struct.pack("<65536h", *range(-32768, 32768))
        with patch("audio_input.subprocess.run") as run:
            self.assertEqual(decode_audio(pcm, (16000, 1)), pcm)
            self.assertEqual(decode_audio(wav_bytes(pcm)), pcm)
            self.assertEqual(decode_audio(b"", (16000, 1)), b"")
        run.assert_not_called()

    def test_accepts_wav_info_metadata(self):
        pcm = b"\x00\x80\xff\x7f"
        wav = wav_bytes(pcm)
        meta = b"LIST" + struct.pack("<I", 4) + b"INFO"
        wav = wav[:4] + struct.pack("<I", len(wav) + len(meta) - 8) + wav[8:36] + meta + wav[36:]
        with patch("audio_input.subprocess.run") as run:
            self.assertEqual(decode_audio(wav), pcm)
        run.assert_not_called()

    def test_fallback_invokes_ffmpeg_once(self):
        pcm = bytes(4410 * 4)
        stereo = wav_bytes(pcm, rate=44100, channels=2)
        for data, fmt in ((stereo, None), (pcm, (44100, 2)), (b"\1\0\2", (16000, 1))):
            with self.subTest(fmt=fmt), patch("audio_input.subprocess.run", wraps=subprocess.run) as run:
                self.assertGreater(len(decode_audio(data, fmt)), 0)
                self.assertEqual(run.call_count, 1)

    def test_truncated_wav_follows_ffmpeg(self):
        truncated = wav_bytes(bytes(1024))[:-16]
        with patch("audio_input.subprocess.run", wraps=subprocess.run) as run:
            self.assertEqual(len(decode_audio(truncated)), 1008)
            self.assertEqual(run.call_count, 1)

    def test_error_statuses(self):
        for data, fmt, status in ((b"invalid", None, 500), (bytes(512), (-1, 1), 400)):
            with self.subTest(fmt=fmt), self.assertRaises(AudioError) as err:
                decode_audio(data, fmt)
            self.assertEqual(err.exception.status, status)


if __name__ == "__main__":
    unittest.main()
