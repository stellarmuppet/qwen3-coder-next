// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Coefficient preparation for the Qwen3-Coder-Next model.

#include "model.h"

#include <loomcxx/buffer.h>
#include <loomcxx/command.h>
#include <loomcxx/kernel.h>
#include <loomcxx/scalar.h>
#include <loomcxx/view.h>

#include <stdfloat>

static LOOM_INLINE float fold_coefficient(float x, bool is_norm,
                                          bool is_decay) {
  if (is_decay) {
    return -loom::scalar::expf(x);
  }
  float biased = x + 1.0f;
  return is_norm ? biased : x;
}

// Fold coefficient transforms once at activation: ordinary widen, centered
// norm (1 + gamma), and decay (-exp(A_log)). Input is the 8-byte staged
// header {count, kind} followed by BF16 payload; output is F32 coefficients.
[[loom::kernel, loom::workgroup_count(32, 1, 1),
  loom::workgroup_size(128, 1, 1),
  loom::symbol("qwen_coder_widen_coefficients")]]
void qwen_widen_coefficients(loom::type::buffer<int> input,
                             loom::type::buffer<float> output) {
  auto origin = Offset{0};
  auto payload = Offset{8};
  auto header = loom::buffer::view<2>(input, {});
  int size = loom::view::load(header, Index{0});
  int kind = loom::view::load(header, Index{1});
  Index elements = loom::index::cast(size);
  loom::assume(loom::predicate::range(elements, 1, 1179648));

  auto input_bf16 = loom::buffer::cast<std::bfloat16_t>(input);
  auto source = loom::buffer::view<loom::type::dynamic>(
      input_bf16, payload, {elements});
  auto target = loom::buffer::view<loom::type::dynamic>(
      output, origin, {elements});

  bool is_norm = kind == 1;
  bool is_decay = kind == 2;
  Index group = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index first = group * Index{128} + lane;

  for (Index i = first; i < elements; i = i + Index{4096}) {
    auto input_value = loom::view::load(source, i);
    float x = static_cast<float>(input_value);
    float y = fold_coefficient(x, is_norm, is_decay);
    loom::view::store(y, target, i);
  }
}

[[loom::command_program, loom::symbol("qwen_coder_widen")]]
void qwen_widen([[loom::launch]] loom::type::buffer<float> output,
                loom::type::buffer<int> input) {
  loom::kernel::launch<qwen_widen_coefficients>(input, output);
}
