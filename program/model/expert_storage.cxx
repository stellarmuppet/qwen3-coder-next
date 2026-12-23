// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Host-paged routed-expert storage geometry.

#include "model.h"


// A cohort can touch at most one slot per key, even with repeated routes.
// Every demanded key beyond the retained quota needs one temporary slot.
[[loom::pure, loom::inline]] Index expert_cache_overflow(Index keys, Index retained,
                                             Index max_routes) {
  Index active = loom::index::min(keys, max_routes);
  Index capacity = loom::index::max(retained, active);
  return capacity - retained;
}

// Return the directory stride, all directory bytes, and the number of
// physical slots. Each bank needs slots times its own packed stride.
[[loom::pure, loom::inline]] ExpertCacheExtentResult
expert_cache_extent(Index keys, Index layers, Index retained, Index max_routes) {
  Index zero = Index{0};
  Index extra = expert_cache_overflow(keys, retained, max_routes);
  bool enabled = layers != zero;
  Index overflow = enabled ? extra : zero;
  Index slots = loom::index::madd(layers, retained, overflow);
  Index granule = Index{32};
  Offset alignment = Offset{256};
  Index rounded = keys + granule;
  Index blocks = rounded / granule;
  Offset stride = loom::index::scale(blocks, alignment);
  Offset directories = loom::index::scale(layers, stride);
  return {stride, directories, slots};
}

// One E4M3FN matrix record is 1 MiB of codes followed by 64 BF16 block
// scales (128 bytes), 16-byte aligned: 1,048,704 bytes.
[[loom::pure, loom::inline]] Offset qwen_expert_extent() {
  return Offset{1048576} + Offset{128};
}

// Return the directory stride, all directory bytes, the per-projection bank
// bytes (all layers), and the combined expert cache extent.
[[loom::pure, loom::inline]] QwenCacheExtent qwen_cache_extent(Index host,
                                                   Index retained) {
  auto zero = Index{0};
  auto active = retained != zero;
  auto layers = active ? host : zero;
  auto extent = expert_cache_extent(Index{QwenExpertsCount}, layers, retained,
                                    zero);
  auto bank = loom::index::scale(extent.slots, qwen_expert_extent());
  auto payload = loom::index::scale(Index{3}, bank);
  return {layers, extent.stride, extent.directories, bank,
          extent.directories + payload};
}

[[loom::pure, loom::inline]] Offset qwen_overflow_bytes(Index tokens, Index retained) {
  auto routes = tokens * Index{QwenRoutesPerToken};
  auto extra = expert_cache_overflow(Index{QwenExpertsCount}, retained, routes);
  return loom::index::scale(extra, qwen_expert_extent());
}

// Return the expert cache layout through the model hook. The cache starts at
// feature_origin(capacity), holds directories first, then gate/up/down banks.
[[loom::pure, loom::inline]] QwenCacheBytes qwen_cache_bytes(Index capacity) {
  auto storage = loom::template_apply<qwen_expert_storage>(capacity);
  auto origin = qwen_feature_origin(capacity);
  auto end = origin + storage.total_bytes;
  auto clear_end = origin + storage.directory_bytes;
  return {storage.host_layers, origin, storage.total_bytes, clear_end, end,
          storage.directory_bytes};
}

// --- Expert storage providers --------------------------------------------

[[loom::pure]]
LOOM_TEMPLATE_DEF(qwen_expert_storage)
QwenExpertStorage qwen_expert_storage_provider(Index tokens) {
  auto layers = qwen_layers();
  auto host = qwen_coder_host_layers;
  auto retained = qwen_coder_retained;
  auto cache = qwen_cache_extent(host, retained);
  return {layers.layers - host, cache.total_bytes, cache.directory_bytes};
}

[[loom::pure]]
LOOM_TEMPLATE_DEF(qwen_expert_bounds)
QwenExpertBounds qwen_expert_bounds_provider() {
  auto experts = loom::template_apply<qwen_experts>();
  auto host = qwen_coder_host_layers;
  auto retained = qwen_coder_retained;
  auto active = host != Index{0};
  auto quota = active ? retained : Index{0};
  return {quota, experts.experts};
}

[[loom::pure]]
LOOM_TEMPLATE_DEF(qwen_expert_records)
QwenExpertRecords qwen_expert_records_provider(Index tokens,
                                               Index verification) {
  return {true, Index{8}};
}

[[loom::pure]]
LOOM_TEMPLATE_DEF(qwen_expert_strides)
QwenExpertStrides qwen_expert_strides_provider(Index gate_bytes,
                                               Index down_bytes) {
  auto stride = qwen_expert_extent();
  return {stride, stride};
}

[[loom::pure]]
LOOM_TEMPLATE_DEF(qwen_expert_placement)
QwenExpertPlacement qwen_expert_placement_provider() {
  auto host_layers = qwen_coder_host_layers;
  auto retained = qwen_coder_retained;
  auto layers = qwen_layers();
  auto host = layers.layers - host_layers;
  auto cached = retained != Index{0};
  auto first = cached ? host : layers.layers;
  return {host, first, retained};
}
