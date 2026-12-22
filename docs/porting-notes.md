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
3 projections x 1,048,704-byte records). The development W7900 reports a
`67,181,277,184`-byte (`62.57 GiB`) GTT limit, so the served `fp8-paged`
variant in `model.json` sets `qwen_coder.experts.host_layers = 40` and
`qwen_coder.experts.retained = 128`:

- host binding (`%cold`): 40 layers x 3 projections x 512 experts =
  `64,432,373,760` bytes in device-visible host RAM;
- device binding (`%parameters`): dense/shared/embedding/head weights plus the
  remaining 8 resident routed-expert layers, `16,034,205,696` reserved bytes;
- device expert cache: 40 layers x 128 retained experts x 3 projections =
  `16,108,093,440` bytes in the residual arena;
- prepacked expert records keep E4M3 codes and BF16 block scales verbatim;
  there is no per-token decode or repack.

On hardware with at least 72 GiB of GTT-visible host memory, setting
`qwen_coder.experts.host_layers = 48` uses the source default and moves all
routed-expert banks to the host binding. `host_layers` accepts `0..48`.

Qwen4-specific PLE, QSA, hyperconnections, and DFlash2 are not carried over.
The package implements the standard residual flow and Qwen3-Coder chat
template directly. The GDN gated RMSNorm multiplies the normalized recurrence
output by `linear_attn.norm.weight` and `SiLU(z)` (including the `z` factor).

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

## Remaining limits

- The local variant keeps 8 of 48 routed-expert layers device-resident because
  of the W7900 GTT limit (see above).
- Warmup is disk-bound when the checkpoint resides on the SATA archive; copy
  the verified checkpoint to faster local storage if faster cold starts are
  needed.
- The `paged-chat` preset uses `prefill_capacity = 384`, `context_capacity =
  8192`, `rows = 8`, `max_sessions = 8`, and `retained = 128`.
