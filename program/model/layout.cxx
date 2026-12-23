// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3-Coder-Next model geometry and allocation layout.

#include "model.h"

[[loom::inline]] QwenLayers qwen_layers() {
  auto stack = loom::template_apply<qwen_stack>();
  return {stack.groups * Index{4}, stack.groups};
}

[[loom::inline]] QwenPlanes qwen_planes(Index pool) {
  auto stack = loom::template_apply<qwen_stack>();
  auto row_bytes = Offset{2048};
  auto plane_bytes = loom::index::scale(pool, row_bytes);
  auto total = loom::index::scale(stack.groups, plane_bytes);
  return {plane_bytes, Offset{0}, total, total};
}

[[loom::inline]] QwenGdnLayout qwen_gdn_layout() {
  auto stack = loom::template_apply<qwen_stack>();
  auto qk_heads = Index{32};
  auto head_matrix = Offset{65536};
  auto head_history = Offset{768};
  auto qkv_heads = qk_heads + stack.value_heads;
  auto matrix = loom::index::scale(stack.value_heads, head_matrix);
  auto history = loom::index::scale(qkv_heads, head_history);
  return {matrix, matrix + history};
}

[[loom::inline]] Offset qwen_activation_bytes(Index capacity) {
  auto hidden = Index{2048};
  auto row = loom::index::scale(hidden, Offset{2});
  return loom::index::scale(capacity, row);
}

[[loom::inline]] Offset qwen_feature_origin(Index capacity) {
  return qwen_activation_bytes(capacity);
}
