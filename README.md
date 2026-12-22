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
test/                            smoke and boundary checks
  loom/                          Loom check.case kernel unit tests
  run_loom_unit.py               builds libraries and runs loom/ checks
  prefill_boundary.py            live-server exact-capacity regression
  smoke_chat.py                  live-server chat/tool smoke checks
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
  --memory_bytes=44gib \
  --model=model.json \
  --preset=paged-chat \
  --listen=127.0.0.1:18080
```

The first inference request materializes the checkpoint, including reading the
host-paged routed-expert banks from the checkpoint path. On the development
host the package symlinks point at a verified local copy under
`/home/stella/workspace/checkpoints/huggingface/Qwen/Qwen3-Coder-Next-FP8/da6e2ed27304dd39abadd9c82ef50e8de67bdd4c/`
(ignored by git); the cold copy on the SATA `/archive` SSD is the durable
origin. Cold warmup takes roughly 1-2 minutes; the server is idle once warmup
completes.

The `fp8-paged` variant in `model.json` sets
`qwen_coder.experts.host_layers = 48` and `qwen_coder.experts.retained = 256`.
All 48 routed-expert layers occupy `77,318,848,512` bytes (`72.01 GiB`) in
device-visible host RAM; dense/shared/embedding/head weights stay in the device
binding, and the device retains up to 256 experts per layer (`~36.0 GiB`).

KFD also accounts host GTT allocations against the TTM page limit, so the
kernel needs a matching TTM limit as well as a GTT limit. The development host
uses `amdgpu.gttsize=92160 ttm.pages_limit=23592960` on the kernel command line
(both 90 GiB). With the default W7900 GTT/TTM limit of `62.57 GiB` the full
48-layer host bank does not fit; a fallback card can use
`host_layers = 40` with a smaller `retained` quota and the remaining layers
device-resident.

## Validation

Smoke-test a running server with the standard-library-only scripts:

```sh
python3 test/smoke_chat.py --url http://127.0.0.1:18080
python3 test/prefill_boundary.py --url http://127.0.0.1:18080
```

The kernel checks build their own bytecode libraries under the git-ignored
`scratch/loom-test/` directory and run one GPU process at a time:

```sh
python3 test/run_loom_unit.py --device=amdgpu://1
```

See `docs/porting-notes.md` for the verified numerical contract, hardware
limits, regression history, and validation record.
