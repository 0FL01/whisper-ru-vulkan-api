# Local ASR for OpenCode

Single Docker service for Russian/English prompt dictation (CPU by default; optional Radeon RX 6700 XT).

## Map
- `server.py` owns the HTTP wire contracts and serializes inference requests.
- `audio_input.py` decodes once; take the direct path only for validated 16 kHz mono PCM/WAV.
- `inference.py` owns VAD and the official GigaAM ONNX wrapper. The pinned VAD
  loader is adapted at image build time to accept the already decoded waveform.
- `prepare_model.py` exports the pinned HF Multilingual-v2 RNN-T, quantizes encoder weights, and exports VAD.
- `vocabulary.json` maps recognizer spellings; `vocabulary.py` owns contextual rules.
  Verify ambiguous aliases with negative tests; never infer missing words or version digits.

## Invariants
- Keep `127.0.0.1:8001`, existing endpoints and the legacy OpenAI model ID.
  Compose service `whisper-api` and public wire labels do not imply a Whisper backend.
- One worker; sessions initialized once. Same `mixed-attn8` weight-only encoder
  on CPU (`split`: 8 encoder threads, up to 2 auxiliary, no `/dev/dri`) and
  opt-in WebGPU (`docker-compose.gpu.yml`). `ASR_CPU_PROFILE=stock` rolls back
  CPU scheduling only. WebGPU requires all 237 `MatMulNBits` on GPU.
  No automatic CPU fallback. RNN-T advance and VAD always use CPU. See
  `README.md` for mode/profile switches.
- Full-context ASR, `e2e` head, batch size 1, max 30 s per chunk.
  VAD defaults on in every transcription endpoint. `ru-en` is the dictation hint;
  use the deterministic vocabulary, no LLM postprocessing.
- Export and Hugging Face dependencies stay out of the runtime image where practical.
  Never commit models, caches, audio, or runtime profiles.

## Verify
- `docker compose build whisper-api prepare-model && docker compose run --rm prepare-model`
- `docker compose up -d whisper-api` (CPU); see `README.md` for the GPU check.
- `bash .smoke/smoke.sh` and `scripts/measure-rtf audio/sample.wav` against the running service.
- See `README.md` for API details, adapter selection and profiling.

## Commits
- Use conventional subjects with `Changes:` and `Validation:` bullets; add `Notes:` for limitations or rollback.
