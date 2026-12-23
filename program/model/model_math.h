// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Shared numeric carrier types and cross-component helper declarations.

#ifndef QWEN3_CODER_NEXT_LOOM_MODEL_MATH_H_
#define QWEN3_CODER_NEXT_LOOM_MODEL_MATH_H_

#include "model.h"

#include <loomcxx/buffer.h>
#include <loomcxx/index.h>
#include <loomcxx/kernel.h>
#include <loomcxx/numeric.h>
#include <loomcxx/scalar.h>
#include <loomcxx/target.h>
#include <loomcxx/vector.h>
#include <loomcxx/view.h>

#include <stdfloat>

using Float4 = float __attribute__((ext_vector_type(4)));
using Float8 = float __attribute__((ext_vector_type(8)));
using Mask8 = loom::type::vector<loom::type::shape<8>, bool>;
using Int8Vector = signed char __attribute__((ext_vector_type(8)));
using Mask4 = loom::type::vector<loom::type::shape<4>, bool>;
using BFloat4 = std::bfloat16_t __attribute__((ext_vector_type(4)));
using BFloat8 = std::bfloat16_t __attribute__((ext_vector_type(8)));
using F8x4 = loom::type::float8_e4m3fn_t __attribute__((ext_vector_type(4)));

[[loom::symbol("qwen_coder_workgroup_count")]] Index
qwen_workgroup_count(Index work, Index per_worker);

[[loom::symbol("qwen_coder_vector_expf_afn")]] Float4
qwen_vector_expf(Float4 value);

[[loom::symbol("qwen_coder_vector_fmaf")]] Float8
qwen_vector_fmaf(Float8 a, Float8 b, Float8 c);

#endif  // QWEN3_CODER_NEXT_LOOM_MODEL_MATH_H_
