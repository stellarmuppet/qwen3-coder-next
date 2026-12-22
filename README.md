# Qwen3-Coder-Next-FP8 for Loom

A source-defined Loom package for `Qwen/Qwen3-Coder-Next-FP8`, a 48-layer
hybrid model: 36 Gated DeltaNet layers and 12 gated GQA full-attention layers,
with 512 routed experts (top-10) plus one shared expert per layer.

The package implements the published FP8 checkpoint directly:

- E4M3FN 128×128 block-scaled weights for dense projections, shared experts,
  and routed experts.
- Dynamic per-token, 128-input-block E4M3 activation quantization with F32
  block scales, matching the block-W8A8 reference.
- The routed expert bank bound in device-visible host RAM with
  `prepare.host_parameter`; dense weights stay resident on the device.
- The full Qwen3-Coder non-thinking chat template with XML tool calls.
- Native Loom text service v2 (`text_*_v2`) contracts for retained sessions,
  paged KV cache, and packed epochs.

No checkpoint or weight files are committed to this repository. Parameter
paths in `model.json` refer to the original Hugging Face snapshot through its
origin descriptors; `loom-fetch` materializes a relocatable local card.

## Layout

```
model.json                       portable model card
program/                         package source programs
  model/                         Qwen3-Coder-Next model providers
  service/                       shared text service v2 plumbing
motif/                           linear, tensor, and sequence motifs
docs/                            design and bring-up notes
test/                            end-to-end smoke checks
```

## Requirements

- Loom SDK / `loom-serve` built from `hrx-system` `ca2bea57ff` or newer
  (text service v2 ABI).
- A checkpoint copy fetched from `Qwen/Qwen3-Coder-Next-FP8`
  revision `da6e2ed27304dd39abadd9c82ef50e8de67bdd4c`.
- A compute device supported by the source programs. The initial target is the
  primary AMD Radeon PRO W7900 (`amdgpu://1` on the Loom development host).

## Serving

```sh
# In the package directory, after placing local checkpoint links/files.
/home/stella/workspace/venvs/hrx-serve/bin/loom-serve \
  --device=amdgpu://1 \
  --pool_backing=elastic \
  --memory_bytes=40gib \
  --model=model.json \
  --preset=paged-chat \
  --listen=127.0.0.1:18080
```

The first inference request materializes the checkpoint, including reading the
host-paged routed-expert banks from the checkpoint path. On the development
host those files live on the SATA `/archive` SSD, so cold warmup takes roughly
1-2 minutes; the server is idle once warmup completes.

The `fp8-paged` variant in `model.json` sets `qwen_coder.experts.host_layers`
to `40`: the W7900 driver exposes only `62.57 GiB` of GTT-visible host memory,
which cannot hold the full 48-layer routed-expert bank (`72 GiB`). The 40 host
layers use `64,432,373,760` bytes of host storage and the remaining 8 resident
layers use the device pool. The source defaults to `48` for devices with a
larger GTT limit; changing `host_layers` to `48` gives a fully host-resident
routed-expert bank.

## Validation

Smoke-test a running server with the standard-library-only script:

```sh
python3 test/smoke_chat.py --url http://127.0.0.1:18080
```

See `docs/porting-notes.md` for the verified numerical contract, hardware
limits, and validation record.
