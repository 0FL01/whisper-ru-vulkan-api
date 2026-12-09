# Hypothesis ledger

### H-RAW-FFMPEG — FFmpeg removal is already shipped
- Verdict: rejected as a new CPU optimization for native OpenCode PCM.
- Conditions: `401da07` and later, `/asr/raw`, 16 kHz mono S16_LE.
- Result: `decode_audio` takes the direct PCM branch; `401da07` reduced repeated
  conversion and already verifies the fast path. Multipart/other sample rates
  have different costs and are not the baseline of this goal.
- Revisit: profile only if the input contract changes or stage timings implicate
  the direct float conversion itself.
- Evidence: `audio_input.py`, `.smoke/audio_input_tests.py`, commit `401da07`,
  [CPU goal](2026-12-09-cpu-inference.md).

### H-ORT-ARENA — separate allocation high-water from leaks
- Verdict: partial. ORT 1.32.0 BFC arena can retain native scratch after a large
  run; the amount and contribution for the deployed model require real trace.
- Conditions: isolated toy graph `Expand → Mul → ReduceSum`, fixed input shapes,
  one larger intermediate; no production requests. Stock wheel has CPU arena,
  memory reuse and pattern enabled.
- Result: anonymous PSS rose ~16 MiB and survived a small run plus `malloc_trim`;
  deleting the session returned it. With arena disabled or run-option CPU arena
  shrinkage, trim returned it within 8 KiB of baseline. This demonstrates tool
  sensitivity, not a model leak. Shape-plan metadata is a separate mechanism.
- Revisit: drained fixed/varied real requests; if non-plateauing, separate
  allocator, shape pattern and prepack alternatives with the same sequence.
- Evidence: memory audit (agent), [CPU goal](2026-12-09-cpu-inference.md).

### H-HTTP-QUEUE — buffered overload is distinct from a native leak
- Verdict: accepted for lifecycle; production impact not measured yet.
- Conditions: one-worker `ThreadPoolExecutor`, unbounded submission after body read;
  isolated embedded Python 3.13 and request-handler checks.
- Result: a cancelled queued future still held its payload until the worker
  dequeued it; a running native call is not cancelled by cancelling its awaiter.
  Multipart upload rolled to disk and was closed after success, rejection and
  parser failure. Absent a bounded admission slot, queue pressure is transient
  live memory; do not identify it as an allocator leak.
- Revisit: measure a bounded burst and outstanding/started/completed counters;
  add admission before buffering only if the capacity trade-off warrants it.
- Evidence: `server.py` async executor and request handlers; memory audit (agent),
  [CPU goal](2026-12-09-cpu-inference.md).

### H-ZEN3-AVX2 — production binary already executes AVX2
- Verdict: accepted for dispatch, rejected for “just enable AVX2”.
- Conditions: Ryzen 7 5700X, ORT 1.32.0, same prod image and mixed graph; real
  11.29 s `/asr/raw`, default VAD, `perf record` cycles in user space.
- Result: 19k samples, zero reported losses. Multiple sampled addresses in
  ORT's stripped DSO match AVX2/FMA loops when disassembled, e.g. `0x1425e20`
  near `vpmaddubsw ymm`, `vpmaddwd ymm`, and `vfmadd231ps ymm`; `0x149845f`
  likewise. `avx2`/`fma`/`f16c` advertised; no `avx_vnni`/AVX-512. Sampling
  skid and stripped symbols preclude assigning exact sample shares to instructions.
- Revisit: change the kernel, graph, multithreading policy or hardware, not the
  AVX2 compiler switch alone. A scratch GDB dispatch probe separately hit
  both W4A8 and W8A8 MLAS AVX2 kernels and the FP16-to-A8 quantizer; F16C
  converts activations inside the quantizer, not with native FP16 GEMM.
- Evidence: local `perf.data`, `perf-report.txt`, `ort.so`, `asr-ort-dispatch.*`;
  [pinned MLAS dispatch table](https://github.com/microsoft/onnxruntime/blob/fab30a46491a40f5e4c968b80e8a59acbbb91b53/onnxruntime/core/mlas/lib/sqnbitgemm_kernel_avx2.cpp#L1546-L1569);
  [CPU goal](2026-12-09-cpu-inference.md).

### H-NATIVE-PSS-PLATEAU — no monotonic leak on first real-model soak
- Verdict: accepted for the observed plateau, inconclusive beyond the test.
- Conditions: warm 8-thread container; 45 identical speech requests followed by
  18 shape-varying requests (including 65 s through VAD and 30 s VAD-off).
- Result: anonymous PSS stayed 1381.9 MiB across all fixed groups, then rose to
  1709.8 → 1711.7 → 1711.7 MiB. `malloc_trim(0)` reclaimed 262.5 MiB after
  drain; 67.4 MiB above warm remained. FDs 13 and threads 65 after each drain;
  maps 566 → 567, swap 0. Most of the step can be reclaimed from libc;
  remaining pages are not yet attributed to a specific allocator/cache.
- Revisit: longer very diverse/reconnect/error soak; compare `noarena` and
  `enable_mem_pattern=False` independently if post-drain slope reappears.
- Evidence: local `base.json`, [CPU goal](2026-12-09-cpu-inference.md).

### H-THREAD-OVERSUBSCRIPTION — extra workers and hard pinning are not defaults
- Verdict: rejected for 12 global threads and uniform cpuset 0–7 (stock spin);
  partial for separating session thread pools.
- Conditions: same CPU artifact, 7 warm `/asr/raw` samples per input per variant,
  unpinned 8-thread controls before/after. One machine, no controlled co-load.
- Result: 12 global threads and 8 pinned physical CPUs lost at every length.
  6 threads helped the 2 s input only. Eight encoder / two ORT other threads
  cut process threads from 65 to 53 and short p50 from ~169 to 131 ms, but
  11.29 s at 680 ms lies between the controls (653/705); follow-up needed.
- Revisit: spin policy changed, differentiated affinity or explicit co-load.
- Evidence: local sweep JSONs, [CPU goal](2026-12-09-cpu-inference.md).

### H-CPU-SWAP-INT8 — pure INT8 is not a speed upgrade as-is
- Verdict: rejected for the existing block32/a4 INT8 artifact on stock ORT.
- Conditions: same HF revision, `/asr/raw`, 8 threads, default VAD.
- Result: 192/372/811 ms vs mixed controls 169–170/303–311/653–705 ms
  (2/4.81/11.29 s), ~308 MiB more anonymous PSS than first mixed control,
  and one of three JSON outputs differs. No claim for alternative kernels.
- Revisit: different CPU kernel/layout or CPU-specific graph with quality gate.
- Evidence: local `int8.json`, [CPU goal](2026-12-09-cpu-inference.md).

### H-ORT-SPIN — saves active CPU; latency benefit depends on arrival pattern
- Verdict: accepted for CPU time, partial for RTF.
- Conditions: 8 threads, same graph, 9 short requests with 650 ms post-response
  gap, CPU time from process ticks; comparison also run with back-to-back input.
- Result: 1.777 → 0.811 CPU-s/request, 0.387 → 0.001 CPU-s after response;
  138 → 136 ms short p50 at idle cadence vs 170 → 132 ms back-to-back.
  Split pools + no spin interacted negatively in the idle run (147 ms).
- Revisit: alternating rounds under competing inference, budgeted spin and
  per-session policy; validate p95 before adopting. No direct long RTF gain.
- Evidence: local `idle.py`, `idle.txt`, sweep JSON; [CPU goal](2026-12-09-cpu-inference.md).

### H-W4-BLOCK64 — microbenchmark gain does not establish a default upgrade
- Verdict: partial. W4/64, W8/32 with unchanged precision assignments.
- Result: 170/302/641 vs 172/332/659 ms for 2/4.81/11.29 s in neighboring control,
  one of three JSONs differs. Long change is within independent control spread;
  synthetic tile results are shape dependent. No verified quality equivalence.
- Revisit: representative labeled RU/EN dataset and per-shape FP32-A trials;
  leave model default unchanged in this study.
- Evidence: local `blocks.txt`, `mixed64.json`, `base-final.json`.

### H-W4-FP32 — replacing the W4 A8 path loses on stock CPU
- Verdict: rejected as a speed optimization on current ORT and 5700X.
- Conditions: same graph, no spin on both sides, only encoder
  `mlas.qnbit.force_fp32=1` changes W4 runtime path; W8 untouched.
- Result: 159/303/755 ms vs bracketed p50s 131–141/273–290/670–691 ms.
- Revisit: materially different kernel, graph, or ISA; no blind FP16/FP32 switch.
- Evidence: local `w4fp32-nospin.json` and controls.

### H-W8-SYMMETRIC-AVX2 — single-pass signed dot merits an ORT tile experiment
- Verdict: accepted at tile level, unverified in-engine.
- Conditions: symmetric block32, A in [-127,127]; pre-centered int8 B,
  2×4, scalar reference includes extrema. Worst pair magnitude 32512 fits int16.
- Result: 133,120 exact dots, ~1.26× tile speed in 0.09/5.50 MiB tests. No FP
  scale/rounding, actual MLAS prepacking, nor full graph in this prototype.
  W8 is ~25% of profiled encoder node time, so prioritize W4 too.
- Revisit: canary wheel with actual packed kernel and unchanged non-symmetric
  fallback; only then measure contract, RTF and numerical changes.
- Evidence: local `w8dot.cc`, `w8dot.txt`, native ORT profile.

### H-ORT-SMALL-POOLS — run-boundary stop is preferable to blanket no-spin in the first sweep
- Verdict: partial pending reversed-order/load and peak-memory check.
- Conditions: same graph, 8 encoder threads, ORT `force_spinning_stop=1`,
  2 PyTorch and non-encoder ORT threads, BLAS 1, non-encoder ORT spin off;
  5 requests/clip per run, 120 ms gap, stock controls before/after.
- Result: 129/260/595 ms vs pooled 151/283/666 ms; CPU-s/request 2.43 vs
  3.74–3.77; process threads 20 vs 65; post-run PSS 1487 vs 1495–1504 MiB;
  all JSON responses exactly match. Plain run-boundary stop was quicker on
  two clips in this sweep but retained 12–20 MiB more PSS. Capping the encoder
  pool at 4 lost 20–40% wall time, at 6 lost ~7% on longer clips.
- Revisit: full stressed and clean A/B, check peak RSS and transcript equality;
  do not infer general co-load gains from the first short sweep.
- Evidence: local `asr-cpu-next-active` scan/control JSON and [CPU goal](2026-12-09-cpu-inference.md).

### H-CPU-SHARED-ORT — one global pool cuts worker count and scratch footprint
- Verdict: partial: clean prototype pass, stressed/p95 confirmation pending.
- Conditions: same original model bytes, one 8-thread global ORT pool for
  encoder/advance/VAD, PyTorch 2, OpenBLAS 1. No GPU. Five warm runs per clip.
- Result: 119/242/598 ms vs 135/264/632 ms, and 65 s VAD-on stress median
  3.21 vs 3.84 s (three runs). 19 vs 66 threads, warmed PSS 1436 vs 1459 MiB,
  after long stress 1763 vs 1786 MiB, 11/11 JSONs identical. Not an increase
  in the serialized artifact or observed resident memory. Global pools cannot
  assume `force_spinning_stop` applies outside per-session pools.
- Revisit: A/B with reversed order, actual wait/call behavior, tail RTF under
  synthetic and then real competing workload. Compare with H-ORT-SMALL-POOLS.
- Evidence: local `format-shared8.json`, `format-stock.json`.

### H-CPU-LOWER-BITS-BOUND — lower size and faster but not output preserving
- Verdict: rejected as defaults for the tested artifacts; useful upper bound.
- Conditions: old INT4 block32 and transition-only INT8 bundles tested on CPU
  for the first time, same raw OpenCode protocol and session defaults.
- Result: 11.29 s p50 567/580 ms vs 632 ms; both smaller on disk and warmed
  PSS. INT4 changed 6/11 fixture JSONs; transition-only changed 3/11 and hit
  only 6/16 exact terms vs 8/16. Same score for pure INT4 does not prove quality
  equivalence (different outputs and prior Qwen regression on English).
- Revisit: labeled spoken-term A/B and *selective* bit assignment, not blanket
  replacement; prioritize no-weight-change improvements.
- Evidence: local `format-w4only.json`, `format-transition8.json` and stock runs.

### H-CPU-OPT-LOOP-CAST — generic optimizer knobs did not materially cut RTF
- Verdict: rejected as defaults for this graph and ORT 1.32.0.
- Conditions: same CPU graph and weights, enable loop level 2 or cast chain
  elimination on encoder only; 5 warmed repetitions per clip.
- Result: 132/264/626 or 138/268/632 ms vs nearby stock 135/264/632. Differences
  under control variation, no systematic gain. Casts were already only ~3%
  of profiled encoder node time.
- Revisit: demonstrated graph rewrite that targets larger observed costs, not
  repeated generic toggling.
- Evidence: local `opts-loop2.json`, `opts-cast-chain.json`, `format-stock.json`.

Follow-up evidence for H-ORT-SMALL-POOLS: reversed-order synthetic stress
reproduced lower p50/p95 RTF at all three dictation lengths, 28 samples each;
process CPU time -31%, warmed PSS within or below matched stock range. This is
no longer only an idle-sweep effect. Peak RSS under the separate longer-input
suite was 1835 vs 1850 MiB; 10/10 API smoke and exact fixture JSON passed.

Follow-up evidence for H-W8-SYMMETRIC-AVX2: full standalone scaled GEMM (stock
FP32→A8 quant and W8 pack/scales) ran ~1.30× faster across five shapes; includes
A=-128 compatibility scan. ASan/UBSan and full scalar references passed.
Patch apply and reverse check verified on pristine pinned sources. Actual ORT
correction kernel, threadpool, and model transcript impact still require the
patched-wheel A/B. The scope remains only 81 FP32-input W8 nodes; do not
prioritize the six FP16 nodes or claim speed on the 150 W4 nodes.

Follow-up evidence for H-CPU-SHARED-ORT: on two orderings with shared-CPU
pressure, shared8 and split gave comparable p50 but split had lower tail
latency and CPU time (see goal). Keep split as the first rollout candidate;
shared8 remains an option for a future revision, not a simultaneous setting.

### H-CPU-THP — per-process huge-page tuning did not suit the RAM limit
- Verdict: rejected as a default on this host.
- Conditions: smallpool with glibc `malloc.hugetlb=1`; Linux global THP already
  `madvise`, not modified. Nine warm samples per clip.
- Result: ~60–80 MiB more warmed PSS vs nearby controls, only 2 MiB accounted
  as anonymous huge pages at sample, no sufficient latency gain. A dynamic
  block sizing variant without THP also gave no material gain over smallpool.
- Revisit: evidenced DTLB bottleneck and a different allocator/mmap mechanism.
- Evidence: local `clean2-smallpool-thp.json`, `clean2-smallpool-dyn4.json`.

### H-ONE-SHOT-OPTIMIZED — move graph rewriting out of the request
- Verdict: accepted for the native CPU CLI on the pinned model and ORT.
- Result: stock / raw external / preoptimized short p50 2.518 / 2.223 /
  1.267 s, five alternating fresh processes per variant. Reoptimizing the
  preoptimized file took 1.403 s. 16/16 default-VAD JSONs matched HTTP stock.
- Cost: ~596 MiB optimized bundle versus ~546 MiB stock, no changed quantized
  UINT8 weight payload. Host-specific ORT artifact, not for WebGPU.
- Evidence: local benchmark and [native goal](2026-12-09-native-oneshot.md).

### H-ONE-SHOT-PREPACK — cold-prepack cost can dominate first-token latency
- Verdict: accepted for adaptive one-short-segment native routing.
- Conditions: same optimized bundle, standalone Rust CPU EP 1.32.
- Result: normal p50 1.267 s, 909 MiB peak RSS; parallel prepack 0.731 s but
  1303 MiB; disabling prepack 0.820 s and 727 MiB (five warm-cache launches).
  Encoder creation 825 → 112 ms without prepack, with a higher Run cost.
  16/16 full fixture JSONs matched. 4.81 s median 1.49 → 1.01 s, but 65 s
  4.57 → 10.64 s if prepack is disabled for all chunks. Hence ≤5 s and exactly
  one VAD segment only. Parallel with 4/6 threads or no arena still used
  ~1300 MiB; concurrent advance loading was only ~27 ms faster at extra RSS.
- Revisit: full response parity and native length crossover; do not assume
  an uninterrupted long recording benefits, or keep parallel prepack as default
  just for a small lead on the shortest recording.

### H-ONE-SHOT-COMPACT — exact smaller constants can recover disk size
- Verdict: partial. 609 widened FP32 tensors roundtrip exactly via FP16.
- Result: with load-time basic cast folding, bundle shrinks ~50 MiB down to
  essentially stock size. Short p50 (five runs) 1.449 vs 1.267 s for full
  optimized bundle; exact output on the short control. No lossy weight change.
- Revisit: see if compact plus the cold-prepack routing meets the same threshold;
  the user explicitly selected the full-size variant if it is faster.
