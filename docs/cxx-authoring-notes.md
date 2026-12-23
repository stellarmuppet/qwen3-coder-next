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

The dense FP8 projection is now one C++ template
(`dense_fp8_projection<RowsN, Channels, Blocks, RowBlocks>`) instantiated for
all layer shapes. Block quantization uses one shared `quantize_block<Columns>`
helper across the 2048/4096/512/route variants.

## Still Loom IR text

- `program/model/attention.loom` — attention preparation, BF16 paged
  attention, page-split partials/merge, and block-scaled INT8 KV paths.
- `program/model/experts.loom` — routed-expert gate/up/down and combine,
  including the rows-8 shared-route schedules.
- `program/model/weights.loom` — host binding and checkpoint key preparation.
- Service source under `program/service/` remains Loom IR text except the
  existing `qwen3_8/publish.cxx`.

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
  required by pure callers fixed registration-time effect verification.

## Validation on this branch

- Full kernel unit suite: 55 checks pass with the new C++ sources.
- Full-model test server (`model.json`, `paged-chat`, 44 GiB pool):
  registration/parameters ready, `smoke_chat.py` passed, and
  `prefill_boundary.py` passed (383/384/383/382/385/400/500 tokens).
- Single-stream benchmark with `max_tokens=1024`: turn-2 TTFT `6.030 s`,
  prefill `177.3 tok/s`, aggregate output `42.25 tok/s` (published baseline:
  `6.379 s`, `167.6 tok/s`, `39.75 tok/s`). This is a single run, not a
  controlled A/B.

## Next steps if the experiment continues

1. Convert attention preparation and paged attention kernels, including the
   INT8 block8 path; check compile/resource parity and re-run attention tests.
2. Convert routed-expert kernels, preserving the scalar single-route and
   shared-route rows-8 schedules.
3. Convert weight preparation and service plumbing where C++ is clearer.
4. Ask upstream whether C++ source should expose vector math/FMA intrinsics and
   a runtime-step counted loop spelling; both currently need workarounds.
