# Goal: CPU inference speed for OpenCode dictation

Status: complete (same-weight CPU scheduling released; native kernel remains experimental)
Source: December 9 request for CPU profiling and an adaptive implementation plan; subsequent correction prioritizes engine bottlenecks and lower RTF over leak hunting.

## Contract

- Profile the current deployment baseline (`a491697`, Ryzen 7 5700X / Zen 3,
  ORT 1.32.0, `CPUExecutionProvider`, mixed-attn8) using the OpenCode request
  `POST /asr/raw`, 16 kHz mono S16_LE and default VAD. Report warm latency
  across short and longer dictation, separately from stress cases.
- Obtain native bottleneck evidence and rank candidates by measured RTF. Keep
  memory/resource accounting as a regression guard, not a separate leak hunt.
- Prototype promising hypotheses with temporary scripts; preserve production,
  public API, decoding/segmentation semantics, and zero ASR VRAM. A faster model
  variant requires own transcript/term checks; exact output on a small fixture
  set is not proof of quality equivalence. No deploy or commit requested.
- Deliver a prioritized, revisable implementation plan with evidence, gates and
  an explicit next experiment. Track mechanisms in the [ledger](ledger.md).

## Initial state

- `401da07` removed redundant decoding; native 16 kHz PCM already bypasses FFmpeg.
  `c2dc713` quantized 150 matmuls to 4-bit and kept 87 at 8-bit for GPU memory;
  `a491697` moved the same graph to CPU. `accuracy_level=4` was selected on GPU,
  not as an independently demonstrated optimum for Zen 3.
- Published pre-study production `/asr/raw` p50 (8 threads): 158 / 291 / 647 ms
  for 2.00 / 4.81 / 11.29 s. CPU mode has no `/dev/dri`.
- Isolated reproduction: same image, weights mounted read-only, second port,
  temporary instrumentation and fixture data outside Git.

## Route (reorder based on evidence)

1. Establish service-level baselines and compare native PMU/ORT kernel evidence.
2. Repeated fixed inputs then repeated shape changes; measure PSS anonymous/file,
   swap, threads, FD count and memory maps. Compare after idle and allocator trim.
3. Sweep threads, SMT affinity, spin, arena, and eligible graph alternatives;
   measure user-visible output equality and check confidence against a new baseline.
4. Choose the next implementation and define its performance, quality and
   memory gates. No production changes during this goal.

## Round 1 evidence — real `/asr/raw`, native counters and memory

| 7 warm requests per input (p50 ms) | 2 s | 4.81 s | 11.29 s |
|---|---:|---:|---:|
| 8 threads, first control | 170 | 311 | 653 |
| 8 threads, repeated control | 169 | 303 | 705 |
| 6 threads | 158 | 328 | 721 |
| 8 threads, cpuset physical CPUs 0–7 | 217 | 353 | 768 |
| 12 threads | 216 | 355 | 760 |
| 8 threads, no ORT intra-op spinning | 132 | 290 | 673 |
| 8 encoder / 2 other ORT threads | 131 | 281 | 680 |
| 8 threads, CPU arena off | 179 | 308 | 680 |
| Pure INT8 block32/a4 | 192 | 372 | 811 |

All thread/allocator variants matched the three baseline JSONs; pure INT8 did
not. Differences smaller than the variation between controls are not gains.

- Native PMU, 15 consecutive warm 11.29 s requests: ~2.10 user-space IPC,
  13,322 context switches, 1,025 migrations, 94 page faults; these counts
  describe this process under profiling, not contention proof. `perf record`
  sampled active AVX2/FMA quantized loops and the ORT spin-wait neighborhood
  (`pause` at `0x153f4b0`; ~17% at adjacent PCs). The latter is a lead, not a
  guarantee that disabling spin always reduces wall time.
- Memory: anonymous PSS 1382 MiB after warm and after all 45 fixed requests;
  1710–1712 MiB after varying lengths, plateau over three blocks, then 1449 MiB
  after diagnostic libc trim. 13 FDs, 65 threads, no process swap at drained
  checkpoints. No monotonic leak observed in this run; not a multi-hour soak.
  Switching off ORT arenas does not look like a latency improvement.
- Mechanisms and retest criteria: [ledger](ledger.md).

## Round 2–3 evidence — runtime graph and prototypes

- `perf record` plus the isolated GDB dispatch probe show MLAS AVX2/FMA for
  W4A8 and W8A8 on Zen 3. No AVX-VNNI or AVX-512. The *serialized* graph's
  FP16 type is not the runtime type: ORT `CastFloat16Transformer` promotes
  231/237 quantized nodes to FP32 A/output. At `accuracy_level=4` these still
  quantize activations to A8 before GEMM. Only six W8 nodes retain FP16 A;
  all activation quantizers combined account for <1% of sampled user cycles.
- Summed encoder node times in the instrumented ORT run: quantized matmuls
  2739/3976 ms (**69%**), W4 1749 ms and W8 990 ms; `Cast` 112 ms (~3%).
  This is attribution, not an uninstrumented end-to-end latency number.
- With 650 ms between short requests, disabling ORT intra-op spinning changed
  p50 **138 → 136 ms**, CPU time **1.777 → 0.811 CPU-s/request**, and CPU time
  after response **0.387 → 0.001 CPU-s**; the improvement under back-to-back
  inputs (170 → 132 ms short) does not generalize to idle dictation. Splitting
  ORT thread pools (encoder 8, VAD and advance 2) gave 126 ms in this series;
  combining it with no spin gave 147 ms. Treat interaction as non-additive.
- W4/64 + W8/32, same precision assignment: 170/302/641 ms vs neighboring
  control 172/332/659 ms, RTF 0.0849/0.0628/0.0568 vs 0.0858/0.0690/0.0583.
  One of three JSONs differed; the 11.29 s change is smaller than baseline
  variation. Not a default. Tile microbenchmark improvements varied by K/N/M.
- `mlas.qnbit.force_fp32=1` (encoder only, no spinning) changes the W4 path
  from A8 to FP32 while leaving W8 at A8. 159/303/755 ms vs bracketed controls
  131–141/273–290/670–691. No speed reason to switch.
- Standalone AVX2 symmetric W8 dot prototype, 2×4 tile over 32 K values:
  pre-center B, then `abs(B)` × `sign(A,B)` in a single `vpmaddubsw/vpmaddwd`
  pass. Tested 133,120 integer dots against scalar reference, including
  extrema. **1.26×** faster for this isolated tile at both test working sets
  (single pinned core, 0.09 and 5.50 MiB, 15 rounds). Not yet the ORT packed
  path; layout, scale accumulation, prepacking and threading can change the
  result. At the observed W8 share (~25% of summed encoder node time), even
  transferring the full tile gain implies only ~5% less encoder node time in
  a simple Amdahl estimate. Do not extrapolate to HTTP RTF.

## Implementation route (proposed decision gates, not shipped)

1. **Keep the benchmark reproducible.** Use same image, graph, single request
   at a time, native dictation input and alternating A/B rounds. Measure warm
   p50/p95 RTF and CPU-s/request for 2/5/11 s (at least 30 runs per case across
   fresh processes), scheduler counters, stage time and sequence quality. Run
   both human pauses and back-to-back, then replay with the competing inference
   engine active. Measure drained PSS/FDs as a guard, not an optimization target.
2. **Cheap first change: tune ORT scheduling, not affinity.** Test spin off vs
   bounded spin (ORT spin-duration config) independently for encoder and other
   sessions, bracketed by stock 8-thread controls. Keep the candidate only if it
   reduces CPU budget/contended RTF without regressing p95 on short dictation.
   Do not bundle global thread increases, affinity or arena switches with it.
3. **Primary engine work: MLAS matmul tiles.** W4 is the larger opportunity;
   use runtime FP32 A, observed M≈50/108/216, and the hottest K×N pairs
   `4096×1024`, `1024×4096`, `3840×1280`, `1280×3840`. Sweep/cache-profile
   per-shape tile and prepack variants while preserving same weights/A8.
   In parallel port the validated symmetric W8/32 dot idea into a minimal ORT
   patch with original fallback for asymmetry and unsupported ISA. First test
   packing and scale/block rounding with FP32 and FP16 activations, saturation
   cases and random real shapes; then measure encoder RTF using an isolated
   wheel. Do not build a full replacement backend before these gates.
4. **Only then qualify defaults.** Proposed target: reproducible ≥15% RTF gain
   at 2 or 5 s or ≥20% at 11 s, no >5% regression in other p95 cases; if a knob
   saves CPU but not RTF, classify it separately. Require no unexpected changes
   to text/timestamps for tuning-only variants, labeled RU/EN exact-term and
   transcript checks for numeric/weight changes, passing API smoke, no new
   GPU dependency, and bounded post-drain PSS. A smaller gain can justify an
   opt-in, not an unmeasured complex default. If dot improvement disappears
   end-to-end, record the failed gate and redirect to W4 rather than polishing it.

## Reproduction on the research host

Artifacts are untracked in the approved temporary area (contains private speech;
no raw output or profiles in Git). `T=$(cat ~/.cache/opencode-tmp/opencode/asr-cpu-rd-active)`
locates `bench.py` (base/sweep), `second-pass.sh`, `idle.py`, `perf.data`,
`kernel.py`, `native.json`, `export64.py`, `blocks.py`, `w8dot.cc` and their
results. Native `perf` used process-scoped user-space samples; no tracing or
configuration changes on production. All probes finished with benchmark
containers removed. Only this plan and the ledger change in the repository.

## Follow-up contract — same-size acceleration

User follow-up authorizes temporarily stopping production during measurements
and asks to proactively prototype lower CPU RTF. Keep weights unchanged where
possible; any alternative must not increase artifact size or working RAM.
Restore the original production service after tests; no prototype deploy or
commit requested. Compare both idle and shared-CPU scenarios, distinguish
synthetic contention from the actual second inference engine. Follow up on
ORT scheduling and a packed-kernel mechanism in parallel.

Follow-up sweep: ORT's `session.force_spinning_stop` drops spin immediately
between session runs (different mechanism from globally disabling spin).
Coupled with smaller non-encoder pools, stock-weight prototype yielded
**129/260/595 ms** vs pooled **151/283/666 ms** on 2/4.81/11.29 s (7%–15%
shorter RTF), with 20 vs 65 threads, ~35% less CPU time, identical responses,
and no observed increase in warmed PSS. These are exploratory medians,
not tail-latency or saturation qualification. See H-ORT-SMALL-POOLS.

Follow-up split of runtime effects: global ORT pool (8 threads) + thin
PyTorch/BLAS pools gave **119/242/598 ms** on stock weights (135/264/632 ms
control), and **3.21 vs 3.84 s** on 65 s continuous VAD-on dictation. Warmed
PSS decreased 1459 → 1436 MiB, long-run PSS 1786 → 1763 MiB, and all 11 sampled
JSON responses matched. Compare both independent thread-pool candidates under
pressure before choosing a default. See [ledger](ledger.md) for lower-bit
controls and why they are not recommended as defaults.

The `smallpool` prototype passed synthetic CPU contention: 28 warm samples
per clip per mode, two orders, four 65%-duty `stress-ng int64` workers pinned to
four physical cores. Stock → candidate p50 **171/344/807 → 148/304/725 ms**;
p95 **210/389/852 → 156/357/818 ms**. CPU time 4.28 → 2.95 CPU-s/request;
warm PSS 1434–1436 → 1431–1433 MiB. Responses exactly matched. This is a
shared-CPU stress test, not a run of the user's real second inference engine.
Both same-weight prototypes passed 10/10 API smoke checks each.

The W8 prototype now uses the real ORT FP32→A8 quantizer, W8 packed layout,
scales, and 2×4/1×4 tiles. On five representative shapes (M=50/108/216), the
standalone scaled GEMM was **~1.30×** faster, five alternating rounds per shape.
A scalar reference with extreme signed values and ASan/UBSan checks passed;
accumulation order changes FP32 rounding. Its baseline correction kernel is a
stand-in for ORT SGEMM. The opt-in patch applied cleanly to the exact ORT commit
in a scratch tree, targets only the 81 eligible FP32-W8 nodes, and does not add
packed buffers or increase tensor sizes. No patched wheel or full-engine RTF
has been validated; avoid claiming ~30% end-to-end gain from the microbenchmark.

Third exploration pass: shared8 and split were similar in stressed medians
(149/313/721 vs 149/310/721 ms across the three durations), but split was better
in p95 (166/327/761 vs 213/504/929 ms) and CPU-s/request (2.93 vs 3.42; stock
4.48). Dynamic block sizing brought no consistent further gain. The per-process
THP probe raised warmed PSS by ~60–80 MiB without a clear speed advantage, so is
out of scope. Use split for release qualification; keep shared8 experimental.

## Release authorization

The latest user request authorizes verified production deployment and a commit
pushed explicitly to `main`. Roll out the same-weight CPU scheduling profile
only after final packaged-image A/B and API checks. Keep GPU behavior and
`ASR_CPU_PROFILE=stock` as rollback paths. Native AVX2 patch remains out of
release scope until the wheel and full graph pass their own qualification.

## Packaged-image qualification and release

- 28 warmed calls for every audio length/profile under the specified synthetic
  load, two opposite orderings. `stock` → `split` p50 RTF: 0.0890 → 0.0742
  (2 s), 0.0731 → 0.0645 (4.81 s), 0.0719 → 0.0641 (11.29 s). p95 ms:
  204/406/937 → 158/378/789. CPU-s/request 4.345 → 2.970. Clean p50:
  148/301/723 → 134/277/640 ms; peak RSS 1836 → 1822 MiB in long suite,
  after-run PSS 1773 → 1758 MiB. The 30 s VAD-off stress case grew from
  2.20 to 2.34 s; 65 s VAD-on went from 4.73 to 3.61 s (three repetitions).
- Exact JSON parity for 11 inputs; 15 dictionary tests, six audio tests and
  31 OpenCode voice-input tests; CPU `stock`, CPU `split`, GPU and production
  smoke checks all passed (10 each). GPU canary warmed all 237 quantized
  matmuls via WebGPU; production on `127.0.0.1:8001` uses CPU split 8/2 and
  has no `/dev/dri` (20 process threads in live snapshot). Model hash unchanged.
- Rollback: `ASR_CPU_PROFILE=stock docker compose up -d whisper-api`. This
  release does not contain experimental AVX2 code or model artifacts.
  Local evidence under the directory registered by
  `~/.cache/opencode-tmp/opencode/asr-cpu-rollout-active`; fixture contents and
  profiles are deliberately not committed.
