// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3-Coder-Next configuration defaults and geometry providers.

#include "model.h"

// --- Exact configuration defaults ----------------------------------------

[[loom::config("qwen_coder.experts.host_layers"),
  loom::where(loom::predicate::range(0, 48))]]
const Index qwen_coder_host_layers{48};

[[loom::config("qwen_coder.experts.retained"),
  loom::where(loom::predicate::range(0, 512))]]
const Index qwen_coder_retained{128};

[[loom::config("flash_next.image_inputs")]]
const bool flash_next_image_inputs = false;

[[loom::config("flash_next.verification_width"),
  loom::where(loom::predicate::range(0, 16))]]
const Index flash_next_verification_width{0};

[[loom::config("flash_next.dot_packet"),
  loom::where(loom::predicate::range(0, 1))]]
const Index flash_next_dot_packet{0};

[[loom::config("runner.qwen38.mixed_inputs"),
  loom::where(loom::predicate::range(0, 1))]]
const Index runner_qwen38_mixed_inputs{0};

// --- Geometry providers --------------------------------------------------

LOOM_TEMPLATE_DEF(qwen_dimensions)
QwenDimensions qwen_dimensions_provider() {
  return {Index{2048}, Index{16}};
}

LOOM_TEMPLATE_DEF(qwen_stack)
QwenStack qwen_stack_provider() {
  // Twelve architectural groups, each holding three Gated DeltaNet layers and
  // one full-attention layer; 32 Gated DeltaNet value heads.
  return {Index{12}, Index{32}};
}

LOOM_TEMPLATE_DEF(qwen_key_head)
Index qwen_key_head_provider(Index value_head) {
  return value_head / Index{2};
}

LOOM_TEMPLATE_DEF(qwen_experts)
QwenExperts qwen_expert_shape_provider() {
  // 512 routed experts, top-10, intermediate width 512.
  return {Index{QwenExpertsCount}, Index{QwenRoutesPerToken},
          Index{QwenExpertChannels}};
}

LOOM_TEMPLATE_DEF(qwen_uses_dflash)
bool qwen_uses_dflash_provider() {
  return false;
}

// --- Expert storage providers --------------------------------------------

LOOM_TEMPLATE_DEF(qwen_expert_storage)
QwenExpertStorage qwen_expert_storage_provider(Index tokens) {
  auto layers = qwen_layers();
  auto host = qwen_coder_host_layers;
  auto retained = qwen_coder_retained;
  auto cache = qwen_cache_extent(host, retained);
  return {layers.layers - host, cache.total_bytes, cache.directory_bytes};
}

LOOM_TEMPLATE_DEF(qwen_expert_bounds)
QwenExpertBounds qwen_expert_bounds_provider() {
  auto experts = loom::template_apply<qwen_experts>();
  auto host = qwen_coder_host_layers;
  auto retained = qwen_coder_retained;
  auto active = host != Index{0};
  auto quota = active ? retained : Index{0};
  return {quota, experts.experts};
}

LOOM_TEMPLATE_DEF(qwen_expert_records)
QwenExpertRecords qwen_expert_records_provider(Index tokens,
                                               Index verification) {
  return {true, Index{8}};
}

LOOM_TEMPLATE_DEF(qwen_expert_strides)
QwenExpertStrides qwen_expert_strides_provider(Index gate_bytes,
                                               Index down_bytes) {
  auto stride = qwen_expert_extent();
  return {stride, stride};
}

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
