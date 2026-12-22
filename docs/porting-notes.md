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
- Kernel unit suite passes 35 `check.case` checks via
  `python3 test/run_loom_unit.py --device=amdgpu://1`: BF16 linear numerics
  and guards, dense FP8/embedding/norm/quantization/GDN-layout guards,
  attention prepare/read/paged-KV guards, GDN convolve/recur/gate guards,
  routed-expert gate/up/down spill paths and combine, expert-cache route/fill
  roundtrip and capacity guards, routing, output-row selection, token map,
  and storage padding. The BF16 linear regression test also passes with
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
