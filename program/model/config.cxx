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

[[loom::pure]]
LOOM_TEMPLATE_DEF(qwen_dimensions)
QwenDimensions qwen_dimensions_provider() {
  return {Index{2048}, Index{16}};
}

[[loom::pure]]
LOOM_TEMPLATE_DEF(qwen_stack)
QwenStack qwen_stack_provider() {
  // Twelve architectural groups, each holding three Gated DeltaNet layers and
  // one full-attention layer; 32 Gated DeltaNet value heads.
  return {Index{12}, Index{32}};
}

[[loom::pure]]
LOOM_TEMPLATE_DEF(qwen_key_head)
Index qwen_key_head_provider(Index value_head) {
  return value_head / Index{2};
}

[[loom::pure]]
LOOM_TEMPLATE_DEF(qwen_experts)
QwenExperts qwen_expert_shape_provider() {
  // 512 routed experts, top-10, intermediate width 512.
  return {Index{QwenExpertsCount}, Index{QwenRoutesPerToken},
          Index{QwenExpertChannels}};
}

[[loom::pure]]
LOOM_TEMPLATE_DEF(qwen_uses_dflash)
bool qwen_uses_dflash_provider() {
  return false;
}
