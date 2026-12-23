// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Shared Qwen3-Coder-Next geometry, layout, configuration, and provider
// declarations. All model source files use these contracts instead of
// repeating dimensions and template family names.

#ifndef QWEN3_CODER_NEXT_LOOM_MODEL_H_
#define QWEN3_CODER_NEXT_LOOM_MODEL_H_

#include <loomcxx/index.h>
#include <loomcxx/predicate.h>
#include <loomcxx/template.h>

using Index = loom::type::index;
using Offset = loom::type::offset;

// --- Configuration -------------------------------------------------------

[[loom::config("qwen_coder.experts.host_layers"),
  loom::where(loom::predicate::range(0, 48))]]
extern const Index qwen_coder_host_layers;

[[loom::config("qwen_coder.experts.retained"),
  loom::where(loom::predicate::range(0, 512))]]
extern const Index qwen_coder_retained;

[[loom::config("flash_next.image_inputs")]] extern const bool flash_next_image_inputs;

[[loom::config("flash_next.token_count"),
  loom::where(loom::predicate::range(1, 32768))]]
extern const Index flash_next_token_count;

[[loom::config("flash_next.span_capacity"),
  loom::where(loom::predicate::range(1, 2147483647))]]
extern const Index flash_next_span_capacity;

[[loom::config("flash_next.context_capacity"),
  loom::where(loom::predicate::range(64, 262144) &&
              loom::predicate::multiple_of(64))]]
extern const Index flash_next_context_capacity;

[[loom::config("flash_next.pool_capacity"),
  loom::where(loom::predicate::range(64, 2147483584) &&
              loom::predicate::multiple_of(64))]]
extern const Index flash_next_pool_capacity;

[[loom::config("flash_next.verification_width"),
  loom::where(loom::predicate::range(0, 16))]]
extern const Index flash_next_verification_width;

[[loom::config("flash_next.dot_packet"),
  loom::where(loom::predicate::range(0, 1))]]
extern const Index flash_next_dot_packet;

[[loom::config("runner.qwen38.mixed_inputs"),
  loom::where(loom::predicate::range(0, 1))]]
extern const Index runner_qwen38_mixed_inputs;

[[loom::config("qwen38.packet_capacity"),
  loom::where(loom::predicate::range(2, 2147483646) &&
              loom::predicate::multiple_of(2))]]
extern const Index qwen38_packet_capacity;

[[loom::config("qwen_coder.rows"),
  loom::where(loom::predicate::range(1, 1024))]]
extern const Index qwen_coder_rows;

// --- Shared geometry records ---------------------------------------------

inline constexpr long long QwenExpertsCount = 512;
inline constexpr long long QwenRoutesPerToken = 10;
inline constexpr long long QwenExpertChannels = 512;

struct QwenDimensions {
  Index hidden;
  Index query_heads;
};

struct QwenStack {
  Index groups;
  Index value_heads;
};

struct QwenExperts {
  Index experts;
  Index routes;
  Index channels;
};

struct QwenLayers {
  Index layers;
  Index groups;
};

struct QwenPlanes {
  Offset plane_bytes;
  Offset unused;
  Offset total_bytes;
  Offset total_bytes_mirror;
};

struct QwenGdnLayout {
  Offset matrix_bytes;
  Offset stride_bytes;
};

struct QwenExpertStorage {
  Index host_layers;
  Offset total_bytes;
  Offset directory_bytes;
};

struct QwenExpertBounds {
  Index quota;
  Index slots;
};

struct QwenExpertRecords {
  bool grouped;
  Index rows;
};

struct QwenExpertStrides {
  Offset gate_bytes;
  Offset down_bytes;
};

struct QwenExpertPlacement {
  Index host_layers;
  Index first_layer;
  Index retained;
};

struct QwenCacheExtent {
  Index layers;
  Offset directory_stride;
  Offset directory_bytes;
  Offset bank_bytes;
  Offset total_bytes;
};

struct QwenCacheBytes {
  Index host_layers;
  Offset origin;
  Offset total_bytes;
  Offset clear_end;
  Offset end;
  Offset clear_bytes;
};

struct ExpertCacheExtentResult {
  Offset stride;
  Offset directories;
  Index slots;
};

// --- Template families ---------------------------------------------------

[[loom::pure]]
LOOM_TEMPLATE_DECL("qsa.dimensions") QwenDimensions qwen_dimensions();

[[loom::pure]]
LOOM_TEMPLATE_DECL("qwen_sparse.stack") QwenStack qwen_stack();

[[loom::pure]]
LOOM_TEMPLATE_DECL("qwen_sparse.key_head") Index qwen_key_head(Index value_head);

[[loom::pure]]
LOOM_TEMPLATE_DECL("qwen_sparse.experts") QwenExperts qwen_experts();

[[loom::pure]]
LOOM_TEMPLATE_DECL("qwen_sparse.uses_dflash") bool qwen_uses_dflash();

[[loom::pure]]
LOOM_TEMPLATE_DECL("qwen_sparse.expert_storage")
QwenExpertStorage qwen_expert_storage(Index tokens);

[[loom::pure]]
LOOM_TEMPLATE_DECL("qwen_sparse.expert.bounds")
QwenExpertBounds qwen_expert_bounds();

[[loom::pure]]
LOOM_TEMPLATE_DECL("qwen_sparse.expert.records")
QwenExpertRecords qwen_expert_records(Index tokens, Index verification);

[[loom::pure]]
LOOM_TEMPLATE_DECL("qwen_sparse.expert.strides")
QwenExpertStrides qwen_expert_strides(Index gate_bytes, Index down_bytes);

[[loom::pure]]
LOOM_TEMPLATE_DECL("qwen_sparse.expert.placement")
QwenExpertPlacement qwen_expert_placement();

// --- Model layout helpers ------------------------------------------------

[[loom::pure]] [[loom::symbol("qwen_sparse.layers")]] QwenLayers qwen_layers();

[[loom::pure]] [[loom::symbol("qwen_sparse.planes")]] QwenPlanes qwen_planes(Index pool);

[[loom::pure]] [[loom::symbol("qwen_sparse.gdn_layout")]] QwenGdnLayout qwen_gdn_layout();

[[loom::pure]] [[loom::symbol("qwen_coder_activation_bytes")]] Offset
qwen_activation_bytes(Index capacity);

[[loom::pure]] [[loom::symbol("qwen_sparse.feature_origin")]] Offset
qwen_feature_origin(Index capacity);

// --- Expert storage ------------------------------------------------------

[[loom::pure]] [[loom::symbol("expert_cache_extent")]] ExpertCacheExtentResult
expert_cache_extent(Index keys, Index layers, Index retained, Index max_routes);

[[loom::pure]] [[loom::symbol("expert_cache_overflow")]] Index
expert_cache_overflow(Index keys, Index retained, Index max_routes);

[[loom::pure]] [[loom::symbol("qwen_coder_expert_extent")]] Offset qwen_expert_extent();

[[loom::pure]] [[loom::symbol("qwen_coder_cache_extent")]] QwenCacheExtent
qwen_cache_extent(Index host, Index retained);

[[loom::pure]] [[loom::symbol("qwen_coder_overflow_bytes")]] Offset
qwen_overflow_bytes(Index tokens, Index retained);

[[loom::pure]] [[loom::symbol("qwen_coder_cache_bytes")]] QwenCacheBytes
qwen_cache_bytes(Index capacity);

#endif  // QWEN3_CODER_NEXT_LOOM_MODEL_H_
