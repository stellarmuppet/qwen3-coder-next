# Qwen3-Coder-Next-FP8 in Loom

A source-defined [Loom](https://github.com/ROCm/hrx-system/tree/main/loom)
package for [Qwen3-Coder-Next-FP8](https://huggingface.co/Qwen/Qwen3-Coder-Next-FP8),
ported to run locally on an [AMD Radeon Pro W7900](https://www.amd.com/en/products/professional-graphics/radeon-pro-w7900.html)
without a PyTorch/ROCm serving stack in the middle. It's a 48-layer hybrid
model — 36 Gated DeltaNet layers and 12 gated GQA full-attention layers — with
512 routed experts (top-10) plus a shared expert, keeping the checkpoint's
native FP8 weights and running the whole text pipeline through Loom.

## What it's built on

This package is a Loom program, not a Python wrapper. The heavy lifting comes
from the [hrx-system](https://github.com/ROCm/hrx-system) stack:

- **[Loom](https://github.com/ROCm/hrx-system/tree/main/loom)** — the language,
  compiler, runtime, and `loom-serve` inference server used here. Its compiler
  and services emit/load native AMD device code through
  [libamdf](https://github.com/ROCm/hrx-system/tree/main/libamdf), with no ROCm
  SDK dependency required at runtime.
- **[Loom manual](https://rocm.github.io/hrx-system/loom/)** — installation,
  serving, model-card, and authoring docs, linked from the
  [hrx-system README](https://github.com/ROCm/hrx-system). Start there if you
  want to understand the platform or adapt this package.
- **[loom-fun](https://github.com/loom-fun)** — the community side of Loom:
  [loom-dev](https://loom-fun.github.io/loom-dev/) for running/troubleshooting
  models, [loom-skills](https://github.com/loom-fun/loom-skills) for agent
  authoring skills, and [loom-fun models](https://huggingface.co/loom-fun) on
  Hugging Face.
- **[hrx-loom-library](https://github.com/ROCm/hrx-loom-library)** — the
  reusable Loom model/kernel library this port borrows patterns and adapted
  motifs from. See [`NOTICE`](NOTICE) for exact provenance and attribution.

## What's in the box

- E4M3FN 128×128 block-scaled weights for dense projections, shared experts,
  and routed experts — straight from the checkpoint.
- Dynamic per-token, 128-input-block E4M3 activation quantization with F32
  block scales, matching the native block-W8A8 contract.
- All 48 routed-expert layers bound in device-visible host RAM with Loom's
  [`prepare.host_parameter`](program/service/qwen_sparse/prepare.loom#L40), plus a per-layer device expert cache
  (`retained = 256`) and transient spill slots; dense/shared/embedding/head
  weights stay resident on the GPU.
- GQA-coalesced tiled paged attention with FlashDecoding-style split-K decode,
  online softmax, and an 8-bit KV cache: per-channel affine INT8 K over
  64-token page groups (BF16 scale/zero) plus the existing per-token
  32-channel symmetric INT8 V blocks, packed into the same 1088 bytes/token.
- Token-grouped dense FP8 prefill and rows-8 shared-route routed-expert
  records, with scalar fast paths so decode stays fast. More details and
  benchmarks are in [`docs/porting-notes.md`](docs/porting-notes.md).
- Native BF16 router weights (no widening/requantization), fused RMSNorm +
  quantization / SwiGLU + quantization epilogues, and concurrent shared/routed
  expert branches.
- The full Qwen3-Coder non-thinking chat template with XML tool calls.
- Native Loom [text service v2](https://rocm.github.io/hrx-system/loom/serving/model-documents/)
  (`text_*_v2`, see [`prepare.loom`](program/service/qwen_sparse/prepare.loom#L230))
  contracts for retained sessions, paged KV cache, packed epochs, and sampling.

No checkpoint or weight files are committed here. The portable card in
[`model.json`](model.json) points at the original Hugging Face snapshot by
origin descriptors; [`loom-fetch`](https://rocm.github.io/hrx-system/loom/serving/workflows/fetch-and-serve/)
(or `loom-serve` on first load) materializes a relocatable local card with the
weights next to it.

## How it's laid out

```text
model.json                       portable model card
program/                         source programs
  model/                         Qwen3-Coder-Next model providers
    model.h                      shared configuration, geometry, and providers
    model_math.h                 shared numeric carriers and helpers
    config.cxx                   configuration defaults + geometry providers
    layout.cxx                   model layer, plane, GDN, and cache layouts
    expert_storage.cxx           expert extent/layout and records config
    linear.cxx                   dense FP8, BF16, quantization, normalization
    attention.cxx                paged GQA + 8-bit page-affine K / block V kernels
    experts.cxx                  routed expert gate/up/down + combine
    head.cxx                     output selection + sampling
    prepare.cxx                  coefficient widening/norm/decay preparation
    identity.cxx                 model name publication
  service/                       shared text service v2 plumbing
    qwen_sparse/                 decode graph, GDN, attention prep, routing,
                                 expert cache, work/pages, storage prep
motif/                           shared tensor/sequence motifs (C++)
docs/porting-notes.md            numerical contract, kernel design, validation
test/                            smoke and boundary checks
  loom/                          Loom check.case kernel unit tests
  run_loom_unit.py               builds libraries + runs test/loom checks
  prefill_boundary.py            live-server prefill-capacity regression
  smoke_chat.py                  live-server chat/tool smoke checks
```

## Requirements

- A **tip-of-tree `hrx-loom` build with the C++ frontend facades** from
  [`stellarmuppet/hrx-system`](https://github.com/stellarmuppet/hrx-system)
  branch `main` at `ad1e21cf40` (based on
  [`ROCm/hrx-system`](https://github.com/ROCm/hrx-system) `main`
  `ca2bea57ff`). The host-memory (`host_parameter`) support this package
  depends on is not in older packaged releases; the facade commit is proposed
  upstream as draft PR
  [ROCm/hrx-system#4256](https://github.com/ROCm/hrx-system/pull/4256) and
  tracked in
  [ROCm/hrx-system#4255](https://github.com/ROCm/hrx-system/issues/4255).
- A checkpoint copy of
  [Qwen/Qwen3-Coder-Next-FP8](https://huggingface.co/Qwen/Qwen3-Coder-Next-FP8)
  at revision `da6e2ed27304dd39abadd9c82ef50e8de67bdd4c`.
- A Loom-supported compute device. The reference target is an AMD Radeon Pro
  W7900 (`amdgpu://1` on the development host), or another Loom AMD GPU target
  with enough host-visible memory for the expert bank.
- For the full 48-layer `fp8-paged` variant, matching kernel GTT and TTM limits:
  the dev host runs `amdgpu.gttsize=92160 ttm.pages_limit=23592960` (both
  90 GiB), because the 48-layer routed-expert host bank is `72.01 GiB`. If you
  only have the default ~62.5 GiB GTT/TTM limit, use the fallback
  `host_layers = 40` with a smaller `retained` quota (for example 128 or 192);
  see [`docs/porting-notes.md`](docs/porting-notes.md).

## Serving it

From the package directory, with checkpoint files or symlinks in place:

```sh
loom-serve \
  --device=amdgpu://1 \
  --pool_backing=elastic \
  --memory_bytes=44gib \
  --model=model.json \
  --preset=paged-chat \
  --listen=127.0.0.1:18080
```

On the dev box the binary lives under the workspace venv
(`/home/stella/workspace/venvs/hrx-serve/bin/loom-serve`). The first inference
request materializes the checkpoint, including reading the host-paged
routed-expert banks; cold warmup takes roughly 1–2 minutes, then the server
idles near zero until the next request. In the development workspace the
checkpoint symlinks point at a verified local copy under `checkpoints/`, with
the read-only copy on the SATA `/archive` SSD as the durable origin (git-ignored
here).

The `paged-chat` preset in [`model.json`](model.json) runs `rows = 8`,
`context_capacity = 8192`, `prefill_capacity = 384`, `max_tokens = 2048`, and
`max_sessions = 8`. The `fp8-paged` variant sets
`qwen_coder.experts.host_layers = 48` and `qwen_coder.experts.retained = 256`:

- host binding (`%cold`): 48 layers × 3 projections × 512 experts =
  `77,318,848,512` bytes (`72.01 GiB`) in device-visible host RAM;
- device binding (`%parameters`): dense/shared/embedding/head weights,
  `3,147,730,944` reserved bytes, with no device-resident routed layers;
- device expert cache: 48 layers × 256 retained experts × 3 projections,
  ~`36.0 GiB` in the residual arena (prepacked E4M3 codes + BF16 scales copied
  verbatim; no per-token repack).

## Benchmarks

These are informal client-side sanity numbers from the development workstation
**as-is** — the headless compute AMD Radeon Pro W7900 running under a
self-imposed **204 W board power cap** (intentional, due to this machine's stability limitations under
sustained load). They are not a claim about what an uncapped card or a
different host can do. Measurements are from the client over SSE streaming;
the server's raw `/dashboard/telemetry` counters were observed to be **~10%
higher** than the client-observed numbers below, so treat these as conservative.

### Test workstation

These numbers come from this specific box, not a lab-standard benchmark
machine:

- **CPU:** AMD Ryzen Threadripper 3970X (32 cores / 64 threads, single socket)
- **Motherboard:** Gigabyte TRX40 AORUS MASTER (BIOS F7, 2022-09-07)
- **RAM:** 128 GiB DDR4 (8 × 16 GiB dual-rank DIMMs across channels A–D),
  configured at 2133 MT/s
- **GPUs:** 2 × AMD Radeon Pro W7900, 48 GB GDDR6 each (46,064 MB visible to
  the driver, 384-bit memory bus). Both links are PCIe Gen 4 ×16
  (`16 GT/s`, 16 lanes); `0000:4c:00.0` is the headless compute card and
  `0000:23:00.0` is the display card
- **OS:** Fedora Linux 45 (KDE Plasma), kernel `7.3.9-300.fc45.x86_64`
- **Storage:** 3 × 1 TB Sabrent Rocket 4.0 NVMe SSDs; 2 TB Samsung SSD 870 QVO
  SATA SSD for `/archive`
- **GPU runtime config:** 204 W board-power cap per card, 90 GiB GTT/TTM limits
  (`amdgpu.gttsize=92160 ttm.pages_limit=23592960`), runtime PM disabled
  (`amdgpu.runpm=0`)

Workload is the streaming multi-turn coding prompt pair (x86 assembly quicksort
-> PPC64 follow-up on one stream; ARMv8 -> LLVM IR on the second, alternating
across higher stream counts), greedy decoding, `max_tokens = 1024` per turn.
All turns hit the 1024-token cap. The headline unit here is prefill throughput
(`prompt_tokens / TTFT`) vs TTFT; turn 2 is the long ~1068-token prefill after
the first 1024-token answer. Numbers below are the post-promotion live sweep
(`2026-12-22`, C++ authoring + page-affine K KV cache).

| Streams | Turn-2 TTFT mean / max | Prefill throughput (aggregate) | Per-stream prefill | Aggregate output |
|---:|---:|---:|---:|---:|
| 1 | 5.528 s / 5.528 s | 193.4 tok/s | 193.4 tok/s | 43.74 tok/s |
| 2 | 10.598 s / 11.210 s | 190.5 tok/s | 101.1 tok/s | 56.04 tok/s |
| 4 | 20.035 s / 21.765 s | 196.3 tok/s | 53.7 tok/s | 73.56 tok/s |
| 8 | 38.118 s / 42.846 s | 199.4 tok/s | 28.3 tok/s | 89.62 tok/s |

Turn 1 is the tiny 26-token prompt; its mean TTFT was
`0.248 / 0.398 / 0.630 / 1.049 s` for `1 / 2 / 4 / 8` streams, with aggregate
prefill `104.8 / 130.6 / 165.0 / 198.1 tok/s`. The script that produced this is
`tools/bench-qwen-chat.py` in the companion workspace; it also supports
`--mode sweep --stream-counts 1,2,4,8`.

## Validation

Smoke-test a running server with the standard-library-only scripts:

```sh
python3 test/smoke_chat.py --url http://127.0.0.1:18080
python3 test/prefill_boundary.py --url http://127.0.0.1:18080
```

The kernel checks build bytecode libraries under the git-ignored
`scratch/loom-test/` directory and run one GPU process at a time:

```sh
python3 test/run_loom_unit.py --device=amdgpu://1
```

The current suite is 62 `check.case` checks covering the numerical paths,
layout/storage guards, 8-bit page-affine K / block V preparation, sealing,
partial-page staging and differential attention, token-grouped FP8 prefill,
live-8 shared-route expert math/cache routing, and more. Access-sanitized runs
pass for the changed suites. The live regression
suite also checks prompts at 383/384/385/400/500 tokens plus post-request chat
health. Full validation records, kernel-level benchmark numbers, and the
numerical contract live in [`docs/porting-notes.md`](docs/porting-notes.md).

## Known limits / gotchas

- **GTT + TTM are both required** for the full 48-layer host bank;
  `amdgpu.gttsize` alone doesn't satisfy KFD's TTM accounting check.
- **Warmup is disk-bound** if the checkpoint is only on the SATA archive;
  symlinking a verified local NVMe copy (as on the dev host) makes restarts
  much faster.
- **Prefill granularity is 384 tokens** in the `paged-chat` preset, so longer
  prompts are processed in chunks; the boundary test exists specifically to
  catch regressions around that edge.
- **The KV cache is intentionally 8-bit** — K uses per-channel affine scales
  over 64-token page groups, V keeps per-token 32-channel symmetric blocks —
  rather than BF16: the BF16 kernels remain in-tree as unit-test references,
  while serving uses the quantized path validated against them.
- **Weights are not in this repo.** Fetch from Hugging Face and keep your
  checkpoint path outside git; see [`model.json`](model.json) and
  [`NOTICE`](NOTICE).

## Generated with

The port, tuning, validation runs, benchmark sweep, and documentation in this
session were generated with **DeepSeek V4.1 Flash 1214**
(`deepseek/deepseek-v4.1-flash-1214`) through
[OpenRouter](https://openrouter.ai/). For the record, the OpenRouter dashboard
reports the token cost of this session as **$4.88**.

## Attribution and license

This is an independently owned Loom model package; the weights are distributed
by the Qwen team under Apache-2.0. Source files adapted from
[hrx-loom-library](https://github.com/ROCm/hrx-loom-library) retain their
upstream headers; see [`NOTICE`](NOTICE) and [`LICENSE`](LICENSE) for the full
attribution and Apache-2.0/LLVM license terms.
