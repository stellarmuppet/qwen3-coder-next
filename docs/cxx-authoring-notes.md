# C++ authoring experiment notes

Branch: `experiment/cxx-authoring`. This branch tests moving model source from
Loom IR text to Loom's C++ dialect while preserving the numerical and runtime
contracts.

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
  page-split partials/merge, and block-scaled INT8 KV preparation/partials.
- `program/model/experts.cxx` — routed-expert gate/up/down, combine, and shared
  route scheduling helpers.
- `program/model/linear.cxx` — block quantization, all five dense FP8
  projections, BF16 projections, RMSNorm, residual add, embedding, SwiGLU,
  fused normalization/quantization, fused SwiGLU/quantization, and GDN layout.
- `program/model/model.h` — shared configurations, records, template families,
  geometry constants, and declarations.
- `program/model/model_math.h` — shared numeric carriers and helper declarations.
- `program/model/vector_math.loom` — small Loom fragments for vector operations
  the C++ frontend cannot spell yet (`vector.expf<afn>`, `vector.fmaf`).
- The two pure expert-cache extent helpers were moved from
  `motif/tensor/expert_cache.loom` into `program/model/expert_storage.cxx` so
  they share the model geometry and keep pure effect contracts.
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

- `program/service/qwen_sparse/{decode,routing,expert_cache,gdn}.loom`
- `program/service/qwen3_8/chat_qwen3coder.loom` (generated template/tool
  parser; intentionally not hand-translated)
- `program/model/weights.loom` (runtime parameter-policy loader consumes Loom
  source/bytecode, not C++; see below)
- Remaining shared `motif/` programs.

## Tooling findings

- `loom-import-cxx` and `loom-export-cxx` are available in the SDK venv.
  `loom-export-cxx` is not a one-shot converter for this package: it rejects
  current IR with attributes such as `effect_contract` and template
  declarations. Transliteration is manual/source-level.
- The C++ frontend has vector arithmetic, conversions, reductions, compares,
  selects, loads/stores, collectives, barriers, views, workgroup storage, and
  templates. It does not currently expose source spellings for vector
  transcendental/FMA operations (`vector.expf`, `vector.fmaf`), so those are
  isolated behind `vector_math.loom` helpers where needed.
- C++ `for` loops with runtime step become `scf.while`. Current full-model
  samples still match the published single-stream benchmark within run noise,
  but hot kernels should be checked individually if this is revisited.
- **Keep config definitions and config-reading providers in separate translation
  units.** When `config.def` and a C++ provider that reads it were in the same
  `cxx` file, the frontend constant-folded the default (`retained = 128`)
  instead of emitting `config.get`; this ignored the model-card override
  (`retained = 256`) and caused a runtime device fault. Expert providers now
  live in `expert_storage.cxx`, separate from `config.cxx`.
- Pure effect contracts matter across translation units. C++ definitions do not
  carry source-level `pure` annotations, so a pure `.loom` caller requires
  either a same-module pure-compatible body or a pure declaration contract.
  Keeping pure helpers together and avoiding template.apply inside helpers
  required by pure callers fixed registration-time effect verification. Static
  `LOOM_INLINE` helpers in the same C++ translation unit are inferred as pure
  enough for command/launch-config regions, while calls to declarations from
  another translation unit remain unknown-effect calls. `capture.cxx` therefore
  keeps its capture-shape helper local; the `qwen38.epoch.target` and
  `qwen38.epoch.stages` providers still preserve their template boundaries.
- `target.execution.unit.count` remains unavailable in C++ (tracked upstream),
  so routing/expert-cache/GDN kernels that size grids from it stay in Loom
  until that facade exists or a source spelling is added.
- Launch configuration cannot call a `LOOM_TEMPLATE_DECL` family because the
  imported `template.apply` has unknown effects in the configuration region.
  Capture's PLE-history kernel uses the package's fixed 2048 hidden geometry
  for its 16-group configuration while still applying `qsa.dimensions` in the
  kernel body.
- `buffer::constant` + `buffer::root` gives a typed immutable buffer for UTF-8
  strings; `ConstBytes` parameters map to ordinary Loom `buffer` values so
  host/service code can stay const-correct in C++.
- Inline Low assembly is intentionally target/descriptor-specific and does not
  replace the small target-neutral `vector_math.loom` helpers for
  `vector.expf`/`vector.fmaf`; using it there would make model source depend on
  gfx11 descriptors. The tiny Loom helper remains the portable choice.

## Validation on this branch

- Full kernel unit suite: 55 checks pass with the new C++ sources.
- Full-model test server (`model.json`, `paged-chat`, 44 GiB pool) after the
  service C++ conversions: registration/parameters ready and `smoke_chat.py`
  passed after each service batch.
- Earlier full-model boundary validation: `prefill_boundary.py` passed
  (383/384/383/382/385/400/500 tokens).
- Single-stream benchmark with `max_tokens=1024`, after attention and expert
  conversion: turn-2 TTFT `5.354 s`, prefill `199.7 tok/s`, aggregate output
  `44.86 tok/s` (published baseline: `6.379 s`, `167.6 tok/s`, `39.75 tok/s`).
  This is a single run, not a controlled A/B; the earlier intermediate C++
  checkpoint measured `6.030 s` / `177.3 tok/s` / `42.25 tok/s`.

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
packet offset math. `work.cxx` and `pages.cxx` expose epoch offsets and
token-binding math directly. The converted C++ service files remain large
where they mirror many layout offsets or explicit branch/loop-carried results,
but comments and named records carry the structure better than numbered SSA
values.

Loom IR remains clearer for: packed/bit-level arithmetic, exact target-low
instruction work, and generated template code. The C++ frontend is still
verbose around explicit `index.cast`, buffer casts, and low-level vector
operations; the lowest-level vector math still needs small Loom helpers.

## Upstream tracking

The C++ frontend gaps found during this port are tracked in
[ROCm/hrx-system#4255](https://github.com/ROCm/hrx-system/issues/4255).

## Next steps if the experiment continues

1. Service plumbing under `program/service/` (except generated chat templates)
   where C++ is clearer; keep the runtime-loaded `weights.loom` policy as Loom
   unless the policy loader gains C++ policy support or a generated-artifact
   step is added.
2. Ask upstream whether C++ source should expose vector math/FMA intrinsics and
   a runtime-step counted loop spelling; both currently need workarounds.
3. If this branch is retained, run controlled A/B benchmark repetitions and
   compare compile reports/resource usage for attention/experts.
