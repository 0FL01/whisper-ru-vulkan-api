# Goal: fast native one-shot dictation

Status: complete (native one-shot is production HTTP backend)
Source: user selected the offline-optimized graph path (~596 MiB), authorized
research/development and production downtime if needed.

## Contract
- Cold CLI on send; no persistent ASR/proxy, no Torch, no GPU; after exit all
  runtime memory is released apart from independently reclaimable OS cache.
- Same `mixed-attn8` weights, `ru-en` e2e/full-context, default `/asr/raw`
  semantics (PCM S16_LE mono 16 kHz), VAD, dictionary, text and spans.
- Evaluate the optimized CPU bundle (selected trade-off: ~50 MiB larger),
  and pursue further cold-start savings without growing RAM unnecessarily.
  Existing HTTP deployment is not removed before client migration is proven.
- Report model preparation, process→JSON latency, peak RSS, parity and limitations.

## Route
- Exact ORT 1.32 native library, Rust for control/data path, existing advance
  graph, donor frontend coefficients and VAD segmentation, no custom GEMM.
- A/B stock, raw external data and serialized CPU-optimized graph; test
  skipping repeat optimization and find the biggest remaining stage.
- Verify quiet/short, normal and long RU/EN requests against Python reference.
  Keep experiments/artifacts outside Git. See [ledger](ledger.md).

## Evidence so far
- Native Rust CLI passed a real 2 s recording at 1.18 s before JSON (ORT 34 ms,
  encoder 814 ms, ASR 121 ms). It matches all 16 HTTP reference responses
  including RU/EN, long VAD, silence and sub-window inputs. No resident worker.
- Optimized graph reduces 8,838 → 5,325 nodes; size growth is predominantly
  widened exact FP16 constants. Prototype 609 bitwise-roundtrippable constants
  stored as FP16 with casts took the bundle 624,868,198 → 572,131,464 bytes.
  Need runtime performance/quality qualification before selecting it.
- Five-run short A/B: stock 2.518 s / 1335 MiB peak RSS; raw external
  2.223 s / 938 MiB; optimized 1.267 s / 909 MiB. Parallel prepack hit
  0.731 s at 1303 MiB. Disabling prepack hit 0.820 s at 727 MiB, at cost
  of slower inference after init. Check quality and speech-length crossover.

## Completion
- Implemented and documented [asr-once](../../native/README.md), CPU artifact
  preparation and HTTP/CLI parity check. Final binary uses adaptive packing:
  skip only for a single detected speech segment ≤5 s; pack for longer or
  multiple segments. `--always-prepack` is a same-artifact fallback.
- Final A/B using prepared release bundle, 30 processes at each setting, same
  2 s PCM: adaptive p50/p95 **0.812/0.881 s**, forced prepack **1.265/1.305 s**;
  peak RSS 746 vs 909 MiB. Control stock ONNX Rust p50 2.518 s (five runs).
- Three independent cold pairs, `fincore` verified zero cached bytes for the
  copied encoder sidecar immediately before launch: 1.141–1.228 s cold vs
  0.817–0.837 s warm, including subprocess exit. Only model files were evicted;
  no global cache or production impact. Long 65 s adaptive run ~4.44 s.
- 16/16 full JSONs matched current HTTP; 30/30 exact for each final timing
  mode. Five Rust tests, clippy -D warnings, invalid/empty PCM, cancellation
  and 10/10 production API smoke passed. Torch is never loaded; dictionary
  adapter is a short-lived stdlib-only subprocess. No model or cache tracked.
- Experiments: directory linked by `~/.cache/opencode-tmp/opencode/asr-native-active`.
  Original prototype did not switch production or change the OpenCode plugin.

## HTTP rollout
- Production now keeps only FastAPI and the dictionary resident. It spawns and
  reaps one adaptive `asr-once` per request; the port and OpenCode raw PCM
  transport stay unchanged. Request disconnect killed and reaped a running
  native child before the next request; health checks never started one.
- Canary and production both passed 10 smoke checks and 25 old/new endpoint
  comparisons (including AAC, VAD overrides/off, languages, response formats
  and errors). Five frontend/routing tests, strict Clippy, five audio-input
  tests and 15 dictionary tests passed. The serving image installs neither
  Python ORT nor PyTorch; parent `/proc/1/maps` contains neither native library.
- Production warm-cache 2 s `/asr/raw`: 0.772/0.827 s p50/p95 over 25 calls.
  Idle parent: 53 MiB PSS, zero SwapPss, no children. Old swapped process:
  ~915 MiB resident PSS plus ~521 MiB SwapPss in the comparison snapshot.
- Removed resident Python inference and GPU deployment configuration. Local
  rollback image and source bundle retained; copied scratch models are not
  needed to reproduce results (build them from the pinned source).
