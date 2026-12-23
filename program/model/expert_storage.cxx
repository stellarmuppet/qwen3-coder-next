// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Host-paged routed-expert storage geometry.

#include "model.h"

// One E4M3FN matrix record is 1 MiB of codes followed by 64 BF16 block
// scales (128 bytes), 16-byte aligned: 1,048,704 bytes.
[[loom::inline]] Offset qwen_expert_extent() {
  return Offset{1048576} + Offset{128};
}

// Return the directory stride, all directory bytes, the per-projection bank
// bytes (all layers), and the combined expert cache extent.
[[loom::inline]] QwenCacheExtent qwen_cache_extent(Index host,
                                                   Index retained) {
  auto zero = Index{0};
  auto active = retained != zero;
  auto layers = active ? host : zero;
  auto experts = loom::template_apply<qwen_experts>();
  auto extent = expert_cache_extent(experts.experts, layers, retained, zero);
  auto bank = loom::index::scale(extent.slots, qwen_expert_extent());
  auto payload = loom::index::scale(Index{3}, bank);
  return {layers, extent.stride, extent.directories, bank,
          extent.directories + payload};
}

[[loom::inline]] Offset qwen_overflow_bytes(Index tokens, Index retained) {
  auto experts = loom::template_apply<qwen_experts>();
  auto routes = tokens * experts.routes;
  auto extra = expert_cache_overflow(experts.experts, retained, routes);
  return loom::index::scale(extra, qwen_expert_extent());
}

// Return the expert cache layout through the model hook. The cache starts at
// feature_origin(capacity), holds directories first, then gate/up/down banks.
[[loom::inline]] QwenCacheBytes qwen_cache_bytes(Index capacity) {
  auto storage = loom::template_apply<qwen_expert_storage>(capacity);
  auto origin = qwen_feature_origin(capacity);
  auto end = origin + storage.total_bytes;
  auto clear_end = origin + storage.directory_bytes;
  return {storage.host_layers, origin, storage.total_bytes, clear_end, end,
          storage.directory_bytes};
}
