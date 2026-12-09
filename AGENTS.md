# Local ASR for OpenCode

CPU Docker service for Russian/English dictation. Production baseline:
**offline-optimized ONNX + adaptive prepack** in the Rust `asr-once` binary.

## Map
- `server.py` owns HTTP contracts, timeout/cancellation and one native child at a time.
- `audio_input.py` normalizes to 16 kHz mono s16le; validated PCM/WAV bypass FFmpeg.
- `native/src/` owns model execution, frontend and VAD; `native/prepare.py` creates the host-specific CPU bundle.
- `prepare_model.py` exports pinned Multilingual-v2 RNN-T and `mixed-attn8`; `vocabulary.py`/`vocabulary.json` normalize text in the HTTP parent.

## Invariants
- Keep `127.0.0.1:8001`, existing endpoints/fields/errors and the legacy OpenAI model ID; OpenCode sends `/asr/raw`.
- Use the CPU-optimized graph and ORT 1.32. Skip encoder prepack only for a single segment ≤5 s; pack once for longer/multiple segments. No repeated graph optimization on this bundle.
- No resident model/ORT/PyTorch: model and ORT live in the per-request child; reap it before releasing the slot. Health checks don't load it. No GPU or PyTorch in the serving image.
- Keep full-context `e2e`, batch 1, chunks ≤30 s, default VAD, `ru-en` fallback and deterministic dictionary. Don't infer missing words/digits; negatively test ambiguous aliases.
- Never commit model bundles, profiles, media or caches. Check [the native goal](docs/goals/2026-12-09-native-oneshot.md) and [ledger](docs/goals/ledger.md) before repeating performance experiments.

## Verify
- `docker compose build whisper-api prepare-model && docker compose run --rm prepare-model && docker compose up -d whisper-api`
- `cargo test --locked --manifest-path native/Cargo.toml` and `bash .smoke/smoke.sh`; [README](README.md) has audio tests and benchmarks.

## Commits
- Use conventional subjects with `Changes:` and `Validation:` bullets; add `Notes:` for limitations or rollback.
