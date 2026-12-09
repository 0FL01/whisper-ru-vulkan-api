# Local ASR for OpenCode

Single Docker service for Russian/English prompt dictation on Radeon RX 6700 XT.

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
- One worker; sessions initialized once. Default `mixed-attn8` weight-only
  encoder (INT8 attention/language/transition weights, INT4 elsewhere), FP16
  activations, native `MatMulNBits` on WebGPU/RADV. CPU for RNN-T advance and VAD;
  do not silently run quantized matmuls on CPU. INT8/FP16 rollback is in `README.md`.
- Full-context ASR, `e2e` head, batch size 1, max 30 s per chunk.
  VAD defaults on in every transcription endpoint. `ru-en` is the dictation hint;
  use the deterministic vocabulary, no LLM postprocessing.
- Export and Hugging Face dependencies stay out of the runtime image where practical.
  Never commit models, caches, audio, or runtime profiles.

## Verify
- `docker compose build whisper-api prepare-model && docker compose run --rm prepare-model`
- `docker compose run --rm whisper-api check-vulkan && docker compose up -d whisper-api`
- `bash .smoke/smoke.sh` and `scripts/measure-rtf audio/sample.wav` against the running service.
- See `README.md` for API details, adapter selection and profiling.

## Commits
- Use conventional subjects with `Changes:` and `Validation:` bullets; add `Notes:` for limitations or rollback.
