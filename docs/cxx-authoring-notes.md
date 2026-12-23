# C++ authoring experiment notes

Branch: `experiment/cxx-authoring` (landed on `main`). This branch tests moving
model source from Loom IR text to Loom's C++ dialect while preserving the
numerical and runtime contracts.

## Toolchain baseline

This branch builds against `stellarmuppet/hrx-system` branch `main` at
`ad1e21cf40` (based on upstream `ROCm/hrx-system` `main` at `ca2bea57ff`). That
facade commit is proposed upstream as draft PR
[ROCm/hrx-system#4256](https://github.com/ROCm/hrx-system/pull/4256) and its
context is tracked in issue
[ROCm/hrx-system#4255](https://github.com/ROCm/hrx-system/issues/4255).

## Converted on this branch

- `program/model/identity.cxx` — model name publication.
- `program/model/config.cxx` — configuration defaults and geometry providers.
- `program/model/layout.cxx` — model layer, plane, GDN, and cache layouts.
- `program/model/expert_storage.cxx` — expert record/cache layout and expert
  storage/placement providers.
- `program/model/head.cxx` — output-row selection and sampling.
- `program/model/prepare.cxx` — coefficient widening/norm/decay preparation and
  its command program.
- `program/model/attention.cxx` — query/KV preparation, BF16 paged attention,
  page-split partials/merge, and 8-bit page-affine K / block-scaled V preparation, sealing, and partials.
- `program/model/experts.cxx` — routed-expert gate/up/down, combine, and shared
  route scheduling helpers.
- `program/model/linear.cxx` — block quantization, all five dense FP8
  projections, BF16 projections, RMSNorm, residual add, embedding, SwiGLU,
  fused normalization/quantization, fused SwiGLU/quantization, and GDN layout.
- `program/model/model.h` — shared configurations, records, template families,
  geometry constants, and declarations.
- `program/model/model_math.h` — shared numeric carriers and helper declarations.
- The two pure expert-cache extent helpers were moved earlier from the former
  `motif/tensor/expert_cache.loom` into `program/model/expert_storage.cxx` so
  they share the model geometry and keep pure effect contracts.
- `motif/motif.h` and the shared motif translation units:
  `motif/sequence/cache.cxx`,
  `motif/sequence/qwen3_8/{input,span,packet,feedback}.cxx`, and
  `motif/tensor/{gated_delta,random,sampling,expert_routes,expert_cache}.cxx`.
  All ten `motif/**/*.loom` sources were converted; sequence geometry and
  accessors, feedback packing, packet compaction, expert route grouping/fill,
  GDN update/replay template providers, Philox/Box-Muller primitives, and the
  exact cutoff/shortlist/categorical sampling providers now live in C++.
- `program/service/qwen_sparse/{routing,expert_cache,gdn}.cxx` — routed/shared
  projection and top-k selection, expert-cache route planning/combine kernels,
  and Gated DeltaNet convolution/recurrence/gating/quantization kernels.
  `vector_math.loom` was removed; vector exp/SiLU/FMA now use the C++ vector
  facade.
- Service storage/control/speculation and epoch-packet plumbing moved to
  `program/service/qwen3_8/{storage,speculation,epoch_target,chat_v2}.cxx` and
  `program/service/qwen_sparse/{work,pages}.cxx`, sharing
  `program/service/service.h`.
- Service text/media policy and scheduling moved to
  `program/service/qwen3_8/{media,encode,chat_policy,epoch}.cxx`.
- Service capture, cold preparation, and target dispatch moved to
  `program/service/qwen_sparse/{capture,prepare,epoch_dispatch}.cxx`.
  `capture.cxx` preserves the device capture kernels and command; like the
  original `capture.loom`, it is not listed in `model.json` today.

The dense FP8 projection is now one C++ template
(`dense_fp8_projection<RowsN, Channels, Blocks, RowBlocks>`) instantiated for
all layer shapes. Block quantization uses one shared `quantize_block<Columns>`
helper across the 2048/4096/512/route variants.

## Still Loom IR text

- `program/service/qwen_sparse/decode.loom` (large command program; configured
  kernels are defined across other translation units and need a shared
  kernel/config declaration pattern before conversion)
- `program/service/qwen3_8/chat_qwen3coder.loom` (generated template/tool
  parser; intentionally not hand-translated)
- `program/model/weights.loom` (runtime parameter-policy loader consumes Loom
  source/bytecode, not C++; see below)

The `motif/` tree contains no `.loom` sources.

## Tooling findings

- `loom-import-cxx` and `loom-export-cxx` are available in the SDK venv.
  `loom-export-cxx` is not a one-shot converter for this package: it rejects
  current IR with attributes such as `effect_contract` and template
  declarations. Transliteration is manual/source-level.
- The C++ frontend has vector arithmetic, conversions, reductions, compares,
  selects, loads/stores, collectives, barriers, views, workgroup storage, and
  templates. Our `stellarmuppet/hrx-system` fork `main` at `ad1e21cf40` (atop upstream
  `ca2bea57ff`) adopts portable C++ projections for
  `vector.expf`/`vector.siluf` (including `afn`) and `vector.fmaf`, removing
  the `vector_math.loom` helper island.
- C++ `for` loops with runtime step become `scf.while`. Current full-model
  samples still match the published single-stream benchmark within run noise,
  but hot kernels should be checked individually if this is revisited.
- **Keep config definitions and config-reading providers in separate translation
  units.** When `config.def` and a C++ provider that reads it were in the same
  `cxx` file, the frontend constant-folded the default (`retained = 128`)
  instead of emitting `config.get`; this ignored the model-card override
  (`retained = 256`) and caused a runtime device fault. Expert providers now
  live in `expert_storage.cxx`, separate from `config.cxx`.
- Pure/readonly effect contracts are explicit in C++ through `[[loom::pure]]`
  and `[[loom::readonly]]` on ordinary declarations/definitions and template
  families/providers (adopted in local `hrx-system` `main` at `ad1e21cf40`).
  Cross-TU declarations and `template.apply` preserve those contracts, which
  lets launch configurations, commands, and pure helpers call them directly.
  This replaced the earlier inline-helper workarounds for routing, expert-cache,
  and GDN.
- `loom::target::execution::unit_count()` is available in local `hrx-system`
  `main` and imports as `target.execution.unit.count`; routing, expert-cache,
  and GDN grid sizing now use it directly from C++.
- The sampling policy's original `scf.for` loop used a 256-column runtime step
  with `unroll(8) schedule(recurrence)`. The C++ importer only accepts explicit
  scheduling on nonwrapping counted loops, so the loop is expressed over a
  unit-step iteration count with literal bound arithmetic; this preserves the
  unroll/recurrence contract and emits the same `scf.for`.
- Shared motif symbols whose Loom names collide with C++ config names keep
  explicit `[[loom::symbol(...)]]` bindings: `qwen38_packet_capacity` is
  declared as `packet_capacity_from_bytes`, and `sequence.kv_position_64` as
  `sequence_kv_position_64`.
- `buffer::constant` + `buffer::root` gives a typed immutable buffer for UTF-8
  strings; `ConstBytes` parameters map to ordinary Loom `buffer` values so
  host/service code can stay const-correct in C++.
- Inline Low assembly remains intentionally target/descriptor-specific; it is
  not needed for the vector math now that the portable C++ intrinsics cover
  exp, SiLU, and FMA.

## Validation on this branch

- Initial validation of the routing/expert-cache/GDN conversion used locally
  built `hrx-system` branch binaries. The facades were then adopted into local
  `hrx-system` `main` at `ad1e21cf40`, and the SDK wheel, runtime venv, and
  staged live server were rebuilt from that commit.
- Full kernel unit suite: all tests pass with the new C++ sources, including
  routing, expert-cache, and GDN guards/numerics; re-verified using the default
  `venvs/hrx-serve/bin` tools after the `ad1e21cf40` SDK rebuild and again after
  converting the shared motif sources.
- Full-model test server (`model.json`, `paged-chat`, 44 GiB pool) with the
  branch toolchain: registration/parameters ready, `smoke_chat.py` passed, and
  `prefill_boundary.py` passed (383/384/383/382/385/400/500 tokens). Re-verified
  after the motif conversion, including non-greedy requests (`temperature=0.7`,
  `top_p=0.9`, `top_k=40`, and `top_k=0`).
- The `hrx-system` facade changes pass all 424 `loom/src/loom/import/cxx` tests
  (including new target-query, vector-math, and effect-contract tests).
- Controlled A/B benchmarks with the same branch-built `loom-serve`
  (`ad1e21cf40`), client SSE streaming, greedy decoding, `max_tokens=1024`,
  and the intentional 204 W board cap:
  - Single stream, `--repeat 3`: C++ branch turn-2 TTFT mean **5.414 s** vs
    main **6.445 s** (-16.0%); aggregate prefill **197.5 tok/s** vs
    **165.9 tok/s** (+19.0%); aggregate output **44.25 tok/s** vs
    **38.94 tok/s** (+13.6%).
  - Two streams, `--repeat 2`: C++ branch turn-2 TTFT mean **10.456 s** vs
    main **12.166 s** (-14.1%); aggregate prefill **193.5 tok/s** vs
    **166.1 tok/s** (+16.5%); aggregate output **56.79 tok/s** vs
    **51.22 tok/s** (+10.9%).
  - The main-model numbers on the branch toolchain closely match the published
    baseline (`6.379 s` / `167.6 tok/s` / `39.75 tok/s` single; `12.244 s` /
    `165.3 tok/s` / `51.19 tok/s` two-stream), so the gain is attributable to
    the C++ model conversion rather than the toolchain update. Raw results are
    in `scratch/bench-{cxx-facades,main-branch}-{single,two}.json`; 16-stream
    results were intentionally omitted.

## Legibility comparison (subjective)

The C++ version is generally easier to scan and change for model structure and
shared geometry. `linear.cxx` is 1,187 lines for five dense shapes that were
1,913 lines of repeated IR kernels; the template makes shape parameters and
weight/scale layout explicit once. Attention/expert C++ is still large because
the tuned schedules are preserved, but naming (`Float8`, `OnlineState`,
`route_token`, `expert_route_term`) and helper structure remove SSA bookkeeping.
Service host logic benefits similarly: `storage.cxx`, `prepare.cxx`,
`encode.cxx`, `media.cxx`, `chat_policy.cxx`, and `epoch.cxx` read much more
directly than their SSA-heavy Loom originals, especially multi-result setup and
packet offset math. `routing.cxx`, `expert_cache.cxx`, and `gdn.cxx` replace
the most intricate IR programs with named projections, helpers, and explicit
vector math; the remaining differences are mostly C++ `scf.while` lowering for
runtime-step loops and extra source-level range assumptions required by the
verifier. `work.cxx` and `pages.cxx` expose epoch offsets and
token-binding math directly. The converted C++ service files remain large
where they mirror many layout offsets or explicit branch/loop-carried results,
but comments and named records carry the structure better than numbered SSA
values.

Loom IR remains clearer for: packed/bit-level arithmetic, exact target-low
instruction work, and generated template code. The C++ frontend is still
verbose around explicit `index.cast`, buffer casts, and low-level vector
operations, though the new vector facade covers exp/SiLU/FMA directly.

## Upstream tracking

The C++ frontend gaps found during this port are tracked in
[ROCm/hrx-system#4255](https://github.com/ROCm/hrx-system/issues/4255). The
facade implementation built by this package is the draft upstream PR
[ROCm/hrx-system#4256](https://github.com/ROCm/hrx-system/pull/4256), sourced
from `stellarmuppet/hrx-system` branch `main` at `ad1e21cf40`.

## Next steps if the experiment continues

1. Revise/land the C++ facades through draft upstream PR
   [ROCm/hrx-system#4256](https://github.com/ROCm/hrx-system/pull/4256) and
   [ROCm/hrx-system#4255](https://github.com/ROCm/hrx-system/issues/4255);
   decide whether to add a shared kernel/config declaration header for
   `decode.loom`.
2. Treat generated `chat_qwen3coder.loom` separately with a principled
   generator/upstream approach; keep runtime-loaded `weights.loom` as Loom
   unless policy loading gains C++ support or a generated-artifact step.
3. Run controlled A/B benchmark repetitions with the new branch toolchain and
   compare compile reports/resource usage for attention, routing, experts, and
   GDN.
