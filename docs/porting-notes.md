# Qwen3-Coder-Next-FP8 porting notes

## Checkpoint identity

- `Qwen/Qwen3-Coder-Next-FP8`
- revision `da6e2ed27304dd39abadd9c82ef50e8de67bdd4c`
- architecture `Qwen3NextForCausalLM` (`model_type: qwen3_next`)
- 48 layers, hidden 2048, vocabulary 151,936
- 36 Gated DeltaNet layers + 12 full-attention layers at indices
  `3, 7, ..., 47` (`full_attention_interval: 4`)
- 512 routed experts, top-10, `moe_intermediate_size=512`,
  `shared_expert_intermediate_size=512`
- 40 safetensors shards, 80,407,784,154 bytes total

## Numerical contract

### RMSNorm

The original checkpoint and upstream `Qwen3NextRMSNorm` use centered weights:

```
y = x / sqrt(mean(x^2) + eps) * (1 + weight)
```

with `eps = 1e-6` in F32, cast back to the activation dtype (BF16). This
applies to `input_layernorm`, `post_attention_layernorm`, `model.norm`, and
full-attention `q_norm`/`k_norm`.

`linear_attn.norm.weight` is the exception: it is a plain Gated RMSNorm weight
(with SiLU of `z`) and is **not** centered.

### Block-scaled FP8 linear

Checkpoint `quantization_config`:

- `quant_method = fp8`
- `activation_scheme = dynamic`
- `weight_per_tensor = false`, `act_per_tensor = false`
- `weight_block_size = [128, 128]`
- excluded modules remain BF16: `lm_head`, `model.embed_tokens`, GDN `conv1d`
  and `in_proj_ba`, router `mlp.gate`, and `mlp.shared_expert_gate`

A weight tensor has shape `[out, in]` with E4M3FN codes and a BF16
`weight_scale_inv` grid of shape `[out/128, in/128]`. Dequantization is
`code * weight_scale_inv[out_block, in_block]` (the scale is a multiplier).

A dynamic activation tensor `x` is quantized per token and per 128-element
input block:

```
absmax = max(max(|x_block|), 1e-10)
scale  = absmax / 448
q      = saturate_e4m3fn(x_block / scale)
```

Each output is accumulated in F32 as the sum over K blocks of
`dot(q_block, w_block^T) * activation_scale * weight_scale_inv`, then cast to
the output activation dtype (BF16). Both the dense projection path and routed
experts use this same contract.

### Gated DeltaNet

- `in_proj_qkvz` `[12288, 2048]`: per key head (16 heads), the 768 outputs are
  `[q 128, k 128, value 256, z 256]`. The value group and `z` group cover two
  consecutive value heads.
- `in_proj_ba` `[64, 2048]` (BF16): per key head, the 4 outputs are
  `[b0, b1, a0, a1]`; reshaping yields 32 value-head `b`/`a` values.
- `conv1d` `[8192, 1, 4]` (BF16): depthwise causal convolution over the
  concatenated channels `Q[2048] | K[2048] | V[4096]`, with SiLU. Three
  previous samples are retained in state.
- `beta = sigmoid(b)`, `g = -exp(A_log) * softplus(a + dt_bias)`.
- Q/K are L2-normalized (eps `1e-6`) per 128-element head; output scale is
  `1/sqrt(128)`.
- Recurrent state per value head is `[128 keys][128 values]` F32. The value
  head maps to key head `value_head / 2` (grouped).
- `norm` is a per-head Gated RMSNorm of width 128: RMS normalize the recurrence
  output, multiply by `linear_attn.norm.weight`, multiply by `SiLU(z)`.
- `out_proj` `[2048, 4096]` is block-scaled FP8.

### Full attention

- GQA: 16 query heads, 2 KV heads, head dimension 256, scaling `1/16`.
- `q_proj` `[8192, 2048]` outputs per-head `[query 256 | gate 256]`.
- `q_norm`, `k_norm` are centered RMSNorm over head dimension 256.
- Partial RoPE over the first 64 dimensions, Neox pairing `(i, i+32)`, theta
  `5,000,000`; the remaining 192 dimensions pass through.
- Softmax is F32, causal attention; attention output is multiplied by
  `sigmoid(gate)` before `o_proj` `[2048, 4096]`.

### MoE / shared expert

- Router `mlp.gate.weight` `[512, 2048]` BF16: logits -> softmax F32 over 512
  experts -> top-10 -> renormalize selected probabilities (`norm_topk_prob:
  true`).
- Routed experts: `gate_proj`/`up_proj` `[512, 2048]` E4M3FN block-scaled,
  `silu(gate) * up`, `down_proj` `[2048, 512]` E4M3FN block-scaled.
- Shared expert uses the same gate/up/down shapes in E4M3FN and is multiplied
  by `sigmoid(shared_expert_gate(hidden))`.
- Expert output is the weighted sum of routed experts plus the gated shared
  expert.

## Package architecture

The package follows the Qwen4 `fp8-paged-dflash2` package layout: the command
program receives a resident `%parameters` binding and a host `%cold` binding.
The source defaults to `host_layers = 48`: the device binding contains
dense/shared/embedding/head weights, while the host binding contains the
gathered 48-layer expert banks. The model retains a per-layer MRU expert cache
on device (`retained` experts) and uses transient spill slots for routes beyond
the retained quota.

Qwen3-Coder-Next-FP8 routed experts occupy 72 GiB for 48 layers (512 experts x
3 projections x 1,048,704-byte records). The default W7900 driver exposes a
`67,181,277,184`-byte (`62.57 GiB`) GTT limit and an equally sized TTM page
limit, which cannot hold the full 48-layer routed-expert bank. The live
`fp8-paged` variant therefore requires a matching GTT and TTM limit on the
kernel command line; the development host uses `amdgpu.gttsize=92160` and
`ttm.pages_limit=23592960` (both 90 GiB; `pages_limit` is in 4 KiB pages).
The variant in `model.json` sets `qwen_coder.experts.host_layers = 48` and
`qwen_coder.experts.retained = 256`:

- host binding (`%cold`): 48 layers x 3 projections x 512 experts =
  `77,318,848,512` bytes in device-visible host RAM;
- device binding (`%parameters`): dense/shared/embedding/head weights,
  `3,147,730,944` reserved bytes (no device-resident routed layers);
- device expert cache: 48 layers x 256 retained experts x 3 projections =
  `38,659,424,256` bytes in the residual arena;
- prepacked expert records keep E4M3 codes and BF16 block scales verbatim;
  there is no per-token decode or repack.

`host_layers` accepts `0..48`. On hardware without the raised GTT/TTM limit,
set `host_layers = 40` and a smaller `retained` quota (for example `128` or
`192`) so 8 layers stay in the device binding and the device cache fits the
44 GiB serving pool.

Qwen4-specific PLE, QSA, hyperconnections, and DFlash2 are not carried over.
The package implements the standard residual flow and Qwen3-Coder chat
template directly. The GDN gated RMSNorm multiplies the normalized recurrence
output by `linear_attn.norm.weight` and `SiLU(z)` (including the `z` factor).

## Full-capacity BF16 linear regression

`qwen_coder_bf16_in_proj_ba` (2048 -> 64, GDN `b`/`a`) and
`qwen_coder_bf16_lm_head` (2048 -> 151936) originally reduced 2048 input
channels with `blocks = 2048 / 32 = 64` and `channel0 = block * 32 +
lane * 4`, despite each lane loading `vector<4xbf16>` so all 32 lanes cover
128 channels per block. The resulting channel range extended to 2140 inside a
2048-wide row: it double-counted channels, read into the next row, and at the
final packed token read past the end of the capacity-shaped activation tile.

Both kernels now use 16 blocks with a 128-channel stride
(`channel0 = block * 128 + lane * 4`, range 0..2044). The symptom before the
fix was a degenerate `'!'` completion for prompts at
`prefill_capacity = 384`, followed by persistent degradation of later
requests. `test/loom/linear_bf16_test.loom` checks the exact dot-product
values at full capacity (and lm_head row selection), `test/run_loom_unit.py`
runs the full kernel suite, and `test/prefill_boundary.py` verifies a live
server at 383, 384, 385, 400, and 500 prompt tokens plus post-request chat
health.

## Decode optimization pass

The main decode-path optimizations are implemented at program HEAD:

- **Hoisted block reductions**: dense FP8 projections, BF16 `in_proj_ba`, and
  routed-expert gate/up/down accumulate per-lane vector fragments across the
  K-block loop and perform one final vector and subgroup reduction instead of
  one subgroup reduction per block. The native 128-block E4M3FN scale
  multiplication order is preserved.
- **Runtime-sized launch grids**: hot decode kernels take scalar workload
  counts (token count, output count, span count, or routed task record count)
  read from the epoch/task headers and compute their grid in launch
  configuration. At one-token decode this shrinks e.g. quantization, norm,
  embedding, GDN layout, attention prepare/read, routing select, expert
  combine, and output-row selection from fixed 1024/384/256-workgroup grids to
  the active extent; large prefill epochs retain the tuned caps.
- **Fused epilogues**: `qwen_coder_rmsnorm_quantize_2048`,
  `qwen_coder_swiglu_quantize_512`, and
  `qwen_coder_gdn_gate_quantize` fuse normalization/gating/activation with
  BF16-rounded 128-block activation quantization. The sequential kernels remain
  available for unit reference tests and match bitwise.
- **Concurrent expert branches**: the shared-expert branch and routed-expert
  branch execute in `command.concurrent`; the final route/shared combine joins
  both before the residual add.
- **Native BF16 router weights**: `mlp.gate.weight` and
  `mlp.shared_expert_gate.weight` bind directly from the checkpoint instead of
  widening to F32 during preparation; routing kernels keep their BF16
  coefficients in the native format.

Kernel-level `loom-benchmark --measure=dispatch_complete` measurements at
`flash_next.token_count = 384` with one live token (baseline -> optimized
median): `fp8_in_proj_qkvz` 52.55 -> 49.02 us, `fp8_linear_4096_2048`
29.49 -> 28.86 us, `fp8_linear_2048_512` 7.40 -> 6.87 us,
`bf16_in_proj_ba` 4.01 -> 3.52 us, `expert_gate_up` 65.76 -> 51.24 us,
`expert_down` 32.67 -> 29.28 us, and router projection 6.56 -> 6.08 us.

## Conservative long-context attention step

The next attention step keeps the existing cache format and precision contract:
BF16 K/V storage, F32 scores, online softmax, F32 output accumulation, and BF16
publication. It changes work partitioning and memory access rather than numeric
format:

- **GQA-coalesced workgroups**: one 256-thread workgroup owns one `(token, KV
  head, split)` task; its eight 32-lane subgroups own the eight query heads
  sharing that KV head. Each 16-key K/V tile is staged once in shared memory
  and reused by all eight query heads, replacing eight independent cache reads.
- **Paged block traversal**: the row page map is read once per 64-token page;
  the kernel iterates 16-key subtiles within the page instead of doing a page
  lookup and integer division per key.
- **Subgroup reductions and vector packets**: each lane owns eight contiguous
  query/output channels, uses 16-byte (`vector<8xbf16>`) loads/stores and
  `vector<8xf32>` arithmetic, and reduces dot products with
  `kernel.subgroup.reduce` instead of a 128-thread workgroup reduction per key.
- **FlashDecoding-style split-K decode**: partial workgroups partition the
  visible pages across up to 64 splits, writing F32 online-softmax `{acc, max,
  sum}` states per query head. A merge kernel combines the partials and applies
  the per-channel sigmoid gate. The split count is derived from the live token
  count in launch configuration; short epochs use many splits to fill the GPU,
  while 384-token prefill epochs use one split per KV head.

Local in-tree references were the Qwen3.8-27B tiled GQA attention and split
decode kernels (`attention_prefill_matrix`, `attention_decode_split`,
`attention_spans_split`, and their online-softmax merge) and the Qwen3.8
Flash-Next sparse split-attention merge contract. Published priors shaping the
design are FlashAttention-2 tiling/online softmax (Dao, 2023), FlashDecoding
split-KV decode (Hong et al., 2024), PagedAttention paged KV storage (Kwon et
al., 2023), grouped-query attention head sharing (Ainslie et al., 2023), and
FlashInfer's GQA/paged decode scheduling (Ye et al., 2025). A tensor-core/F16
prefill path was left out of this step; the BF16 KV cache described here was
later superseded by the block-scaled INT8 KV cache documented below.

Kernel-level `loom-benchmark --measure=dispatch_complete` comparison at
`flash_next.token_count = 384`, `context_capacity = pool_capacity = 8192`
(case includes setup + attention launches): one-token decode at position 1023
`536.14 -> 29.14 us` (~18.4x); one-token decode at position 4095 `46.41 us`
for the new pipeline; 384-token prefill `2053.27 -> 291.54 us` (~7.0x).

## 8-bit KV cache: page-affine K, block-scaled V

The original synthetic bake-off selected block-scaled INT8 (32-channel blocks,
BF16 scales) over per-head INT8, E4M3, and E3M4. Real Qwen3-Coder-Next-FP8
captures from two prompts later showed the failure mode that synthetic data
missed: K has large persistent per-channel offsets and channel-specific
outliers (max/median channel RMS ~5.6-5.8x within a head; DC-offset RMS about
0.74-0.84 of centered RMS; top-10 outlier channels shared between the two KV
heads only ~2.1-2.5/10). Overall KV-head RMS was almost equal (~1.01x), so
head-wise scope was already right; the loss was within-head block scaling.

Real-activation measured comparison (two prompts, actual causal attention on
32 query positions/layer in the second half; average relative L2):

| Scheme (K changed, V unchanged block-32) | Attention out | Logit RMSE | Bytes/token/layer |
|---|---:|---:|---:|
| Previous block-32 symmetric K | 0.00394 | 0.01188 | 1088 |
| Static calibrated per-channel K (affine) | 0.02561 | 0.07429 | 1088 |
| Block-32 affine K | 0.00335 | 0.00917 | 1120 |
| Hadamard rotation + centering K | 0.00304 | 0.00725 | 1088 |
| **Per-channel affine K, 64-token page groups** | **0.00275** | **0.00589** | **1088** |

The static calibrated per-channel variant (KVQuant-style stale scales without
outlier handling) degraded badly when channel ranges shifted between prefixes,
so the production design uses online page-group sealing. It cuts attention
output error by ~30%, logit RMSE by ~50%, and probability TV by ~53% while
keeping the cache at `1088 B/token/layer`; V remains unchanged.

Format and layout:

- **K**: per KV head and channel, signed affine INT8 over each 64-token logical
  page group. `scale = (max-min)/255`, `zero = min + 128*scale`, BF16 scale and
  zero, clamp `[-128,127]`, reconstruction `code*scale + zero`. Constant
  channels store `scale=0` and reconstruct via `zero`.
- **V**: unchanged per token, per KV head, per 32-channel block symmetric INT8
  (`scale = absmax/127`, BF16 scale, clamp `[-127,127]`).
- Each layer plane is still `69,632` bytes per 64-token page:
  - K codes `[64][512] i8` = 32,768 B
  - V codes `[64][512] i8` = 32,768 B
  - V scales `[64][16] bf16` = 2,048 B (32 B/token)
  - K affine table `512 x (bf16 scale, bf16 zero)` = 2,048 B
- Cache page remains 12 layers x 69,632 B live data padded to `851,968` bytes
  (`13 x 64 KiB`) for elastic virtual-mapping alignment; per-token K+V storage
  is unchanged at 1,088 B/token/layer.
- `qwen_coder_attn_kv_prepare_block8` computes rotated BF16 K into the epoch
  scratch and immediately publishes V into the page. It writes no K codes.
- `qwen_coder_attn_kv_seal_block8` runs after prepare for each attention layer:
  - active token at `pos % 64 == 63` seals its full page, reducing per channel
    across the page's 64 K values (active scratch for this epoch, persistent
    BF16 staging for earlier epochs) and writing K codes/affine table plus a
    sealed flag byte in the page padding (`page_base + 835,584 + layer`);
  - the tail token of each row with a partial page clears the sealed flag and
    commits that page's active BF16 K rows into persistent staging.
- Persistent BF16 K staging (`12 layers x 64 tokens x 512 channels x bf16 =
  786,432 B/row`) is appended to the row-table root after the row records and
  page maps, so it is fully backed by the text service and survives across
  epochs. It adds ~0.75 MiB per row (6 MiB at `rows=8`) outside the KV pool.
- `qwen_coder_attention_partial_block8` checks the sealed flag per page:
  sealed pages dequantize K via the per-channel affine table; partial pages
  read BF16 K from row staging. V always dequantizes from its per-token block
  scales in the reintegrated plane.
- Old BF16 preparation/attention kernels remain in-tree as unit-test oracles.

Unit coverage (`test/loom/kv_block8_test.loom`, 6 cases) includes full-page
affine K/V vs BF16, full/partial/multi-page attention differentials, split
epoch vs single epoch bitwise equality across a page seal, multi-row mapping
layout, row reuse with stale staging, and 64-byte end guards; access-sanitized
runs pass.

Local `loom-benchmark --measure=dispatch_complete` results on gfx11 (batch 32,
50 batches; pool/context 4096; production-shaped width 512):

- `attn_kv_prepare_block8`: decode 2.93 -> **2.51 us**; 384-token prefill
  7.34 -> **6.82 us**.
- `attn_kv_seal_block8`: decode commit **3.33 us/layer/token**; full page seal
  **80.31 us/layer** (amortized ~15 us/layer/token over 64 tokens); 384-token
  prefill (6 page seals, grid 256) **256.13 us/layer**.
- Attention+merge: 4096-token decode sealed pages 36.90 -> **37.98 us**
  (+2.9%), partial-page path **36.13 us** (-2.1%); 384-token prefill
  374.20 -> **366.15 us** (-2.2%).
- Compile report: attention occupancy unchanged at 37% (LDS-limited); VGPR
  52 -> 56, SGPR 32 -> 34.

Full-model validation: test server `smoke_chat.py`, `prefill_boundary.py`
(383/384/383/382/385/400/500 prompt tokens plus post-request chats), and
single/two-stream 128-token generation (including page-boundary decode and two
concurrent rows) pass. Quick same-card A/B against the pre-change C++ main
source stayed within noise (single wall 6.126 -> 6.170 s, two-stream wall
8.905 -> 8.810 s; turn-2 prefill ~+1.5% each way; 204 W cap preserved).

## Prefill optimization pass

Two prefill bottlenecks were addressed without changing numeric formats or
per-token accumulation order:

- **Token-grouped dense FP8 projections**: each warp task now owns an output
  row and a group of up to four tokens. The weight fragment and weight scale
  are loaded and converted once per 128-channel block, then reused by each
  live token accumulator; the launch grid uses `ceil(tokens / 4)` task groups.
  A scalar fast path remains for groups with only one live token, so
  one-token decode executes the original single-token schedule. The kernels
  preserve each token's F32 block accumulation, BF16 output rounding, and
  decode behavior.
- **Eight-route expert records with shared weight fragments**: grouped expert
  records now contain `slot, live, route[0..7]` (10 `i32` fields, 40 bytes),
  and task-table geometry uses `min(routes, routes / 8 + 512)` records.
  `qwen_coder_expert_gate_up` and `qwen_coder_expert_down` load each weight
  fragment once per K block and apply it to all live routes in the record.
  Gate and up run as separate weight-sharing passes to keep register pressure
  low; single-route records retain a fused scalar fast path for decode.

Kernel-level `loom-benchmark --measure=dispatch_complete` results at 384 live
tokens (same 4096-route prefill workload for experts; dense median of 100 ms
dispatch runs):

- `fp8_in_proj_qkvz`: `19.113 -> 15.312 ms` (1.25x)
- `fp8_linear_4096_2048`: `6.540 -> 4.825 ms` (1.36x)
- `fp8_linear_2048_512`: `0.647 -> 0.452 ms` (1.43x)
- `fp8_linear_512_2048`: `0.663 -> 0.450 ms` (1.47x)
- `expert_gate_up` (rows 4 -> rows 8 shared): `12.315 -> 8.010 ms`
  (1.54x over 4096 routes)
- `expert_down` (rows 4 -> rows 8 shared): `7.918 -> 5.739 ms`
  (1.38x over 4096 routes; route-spread fixture)

At one live token, isolated dispatch checks for the scalar fast paths remain
unchanged (~`65.6 us` expert gate/up and ~`34.9 us` expert down), and the full
model decode rate is unchanged within noise.

End-to-end test-server A/B on the same 44 GiB card, 48 host layers and
`retained = 256`:

- 384-token completion prefill median: `2.867 -> 1.757 s` (1.63x, ~134 ->
  ~219 prompt tok/s), with 0 kernel compile warnings/errors (226 kernels).
- Short-context 64-token decode median: `1.370 -> 1.376 s` (~46.7 -> ~46.5
  output tok/s, unchanged within run variance).
- Device pool retained/peak memory unchanged: `43,312,189,440` bytes committed
  and peak of `47,244,640,256` bytes; expert storage `38,661,267,456` bytes.

## Validation record

Checked on the W7900 development host (`amdgpu://1`, `40gib` device pool):

- All source roots compile for `amdgpu:gfx11-generic`; control roots compile
  for `vm:core`, and `publish.cxx` imports through `loom-import-cxx`.
- Full checkpoint preparation succeeds for the served variant:
  `registration = ready`, `parameters.primary.phase = ready`,
  `host_bytes = 64,432,373,760`, `reserved_bytes = 16,034,205,696`.
- Cold warmup on the first request reads the 40-layer host bank from the
  `/archive` SATA checkpoint copy and took ~105 s; the process and GPU idle at
  0% once warmup completes.
- Chat smoke tests pass through `test/smoke_chat.py`:
  - greedy math (`"What is 2+2?"` -> `2 + 2 = **4**`, `"17*23"` -> `391`);
  - multi-turn history (`"My name is Alice"` remembered);
  - 119-token context retrieval (`ZEBRA-7391`);
  - 289-token XML tool prompt -> parsed `get_weather` call with
    `{"city":"Paris"}` and `finish_reason: tool_calls`;
  - 160-token coherent code generation;
  - four concurrent requests (rows > 1) with independent correct answers;
  - non-greedy sampling (`temperature = 0.8`) completes coherently.
- Profiling-style throughput on the 289-token tool prompt was ~114 prompt
  tok/s (~2.5 s prefill) and ~31 decode tok/s; short prompts prefill at
  ~90-105 tok/s and decode at ~35-41 tok/s.
- Kernel unit suite passes 62 `check.case` checks via
  `python3 test/run_loom_unit.py --device=amdgpu://1`: BF16 linear numerics
  and guards, native FP8 linear numerics and guards (including seven-token
  grouped dense cases with tail guards plus one-token scalar cases),
  rmsnorm/swiglu/GDN-gate fused-vs-sequential bitwise checks, embedding/norm/
  quantization/GDN-layout guards, attention prepare/read/paged-KV guards, the
  tiled GQA attention differential across pages and split partitions, the
  page-affine K / block-scaled V preparation, sealing, partial-page staging and
  differential tests with exact-end guards, GDN
  convolve/recur/gate guards, routed-expert numeric plus live-8 multi-route
  and gate/up/down spill paths and combine, expert-cache route/fill roundtrip,
  capacity guards, and rows-8 full/tail route grouping, routing, output-row
  selection, token map, and storage padding. The BF16 linear, FP8 linear,
  fusion, expert numeric, tiled attention, and block8 KV tests also pass with
  `--sanitizer=access`.
- Live server regression check passes via
  `python3 test/prefill_boundary.py --url http://127.0.0.1:18080`:
  prompts of 383, 384, 383, 382, 385, 400, and 500 tokens all complete
  coherently and a short chat request succeeds after every crossing, followed
  by `python3 test/smoke_chat.py`.
- Live deployment (`live/qwen3-coder-next-loom` @ `3802dc1`, systemd
  `loom-serve-live.service` on port 8080, kernel `amdgpu.gttsize=92160
  ttm.pages_limit=23592960`) reached `registration=ready` and
  `parameters.primary.phase=ready` with `host_bytes = 77,318,848,512`,
  `reserved_bytes = committed_bytes = 3,147,730,944`, device pool peak
  committed `43,413,049,344` bytes of its 44 GiB limit, and expert-cache
  storage `38,661,267,456` bytes. `smoke_chat.py` and `prefill_boundary.py`
  passed against port 8080.

### Optimized HEAD validation (2026-12-21, 44 GiB pool)

- `program/service/qwen_sparse/decode.loom` with fused kernels, dynamic
  workload grids, BF16 router weights, and concurrent shared/routed branches
  compiles for `amdgpu:gfx11-generic` (225 kernels, 0 warnings/errors) and
  serves the full 48-host-layer / `retained = 256` variant.
- `test/smoke_chat.py` and `test/prefill_boundary.py` pass on port 18080 after
  the optimization pass (383, 384, 383, 382, 385, 400, and 500 prompt tokens
  plus post-request chat health).
- The block-scaled 8-bit KV cache path also passes both scripts, with 226
  kernels compiled and no warnings or errors, plus a coherent 2048-token
  chunked prefill; short-context decode measured ~47.9 output tok/s and
  384-token prefill measured ~2.96 s (~130 prompt tok/s) on the test server
  during this pass.
- Device pool after preparation/requests: peak committed
  `43,312,189,440` bytes of the `47,244,640,256`-byte (44 GiB) limit,
  expert-cache storage `38,661,267,456` bytes, and workspace committed
  `885,460,992` bytes; no elastic pool exhaustion or over-budget events.
- Steady decode throughput measured ~42.9-47.6 output tok/s across 128/256-token
  generations (test server ~46.9-47.6 tok/s; promoted live port 8080 ~42.9-44.9
  tok/s; short-prompt baseline was ~35-41 tok/s). A 536-token prompt completed
  prefill at ~4.46 s (~120 prompt tok/s).
- All 46 unit `check.case` checks pass, and access-sanitized checks pass for
  the BF16, FP8, fused-epilogue, and expert numeric suites.

### Prefill optimization validation (2026-12-21, 44 GiB pool)

- The final token-grouped dense FP8 and rows-8 shared-route expert path passes
  `test/smoke_chat.py`, `test/prefill_boundary.py` (383, 384, 383, 382, 385,
  400, 500 prompt tokens plus post-request chats), and a coherent 2048-token
  chunked prompt (9.66 s) on the test server, with 226 kernels compiled and
  0 warnings/errors.
- Controlled test-server A/B on the same card: 384-token prefill median
  `2.867 -> 1.757 s` (1.63x), short decode median `1.370 -> 1.376 s`
  (unchanged within noise), and device pool committed/peak unchanged at
  `43,312,189,440` bytes of the `47,244,640,256`-byte limit.

## Remaining limits

- The full 48-host-layer variant requires matching raised GTT and TTM limits
  (`amdgpu.gttsize` alone is insufficient on kernels where KFD checks the TTM
  page limit); see above.
- Warmup is disk-bound when the checkpoint resides on the SATA archive; the
  development host now symlinks the package to a verified local copy under
  `/home/stella/workspace/checkpoints/` (git-ignored) for faster cold starts,
  while `/archive` remains the durable read-only origin.
- The `paged-chat` preset uses `prefill_capacity = 384`, `context_capacity =
  8192`, `rows = 8`, `max_sessions = 8`, and `retained = 256`.
