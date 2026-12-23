// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3.8 ordinary/mixed input record accessors.

#include "../../motif.h"

using Index = loom::type::index;
using Offset = loom::type::offset;
using Bytes = loom::type::buffer<unsigned char>;

[[loom::inline]]
int qwen38_input_token(Index mixed, Index capacity_value, Bytes inputs,
                       Index input_value) {
  loom::assume(loom::predicate::range(capacity_value, 1, 2147483647));
  Index capacity = capacity_value;
  loom::assume(loom::predicate::ge(input_value, 0) &&
               loom::predicate::lt(input_value, capacity));
  Index input = input_value;
  Offset origin{0};
  Index c0{0};
  Index c1{1};
  Index c8{8};
  bool is_mixed = mixed != c0;
  Index stride = is_mixed ? c8 : c1;
  auto inputs_i32 = loom::buffer::cast<int>(inputs);
  auto view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      inputs_i32, origin, loom::type::indices{capacity, stride});
  return loom::view::load(view, input, Index{0});
}

[[loom::inline]]
void qwen38_input_store_token(Index mixed, Index capacity_value, Bytes inputs,
                              Index input_value, int id) {
  loom::assume(loom::predicate::range(capacity_value, 1, 2147483647));
  Index capacity = capacity_value;
  loom::assume(loom::predicate::ge(input_value, 0) &&
               loom::predicate::lt(input_value, capacity));
  Index input = input_value;
  Offset origin{0};
  Index c0{0};
  Index c1{1};
  Index c8{8};
  bool is_mixed = mixed != c0;
  Index stride = is_mixed ? c8 : c1;
  auto inputs_i32 = loom::buffer::cast<int>(inputs);
  auto view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      inputs_i32, origin, loom::type::indices{capacity, stride});
  loom::view::store(id, view, input, Index{0});
}

// Qwen's interleaved M-RoPE partitions 32 frequency pairs into temporal,
// height, and width counts [11,11,10].
[[loom::inline]]
int qwen38_input_position(Index mixed, Index capacity_value, Bytes inputs,
                          Index input_value, Index lane, int linear_position) {
  Index c0{0};
  bool is_mixed = mixed != c0;
  int position = linear_position;
  if (is_mixed) {
    Offset origin{0};
    Index c2{2};
    Index c3{3};
    Index c32{32};
    Index pair = lane % c32;
    Index axis = pair % c3;
    Index field = axis + c2;
    loom::assume(loom::predicate::range(capacity_value, 1, 2147483647));
    Index capacity = capacity_value;
    loom::assume(loom::predicate::ge(input_value, 0) &&
                 loom::predicate::lt(input_value, capacity));
    Index record = input_value;
    auto inputs_i32 = loom::buffer::cast<int>(inputs);
    auto view = loom::buffer::view<loom::type::dynamic, 8>(
        inputs_i32, origin, loom::type::indices{capacity});
    position = loom::view::load(view, record, field);
  }
  return position;
}

// Zero selects vocabulary lookup. Nonzero offsets address an F32 feature row
// inside this same immutable input allocation.
[[loom::inline]]
Offset qwen38_input_feature(Index mixed, Index capacity_value, Bytes inputs,
                            Index input_value) {
  Index c0{0};
  bool is_mixed = mixed != c0;
  Offset feature{0};
  if (is_mixed) {
    loom::assume(loom::predicate::range(capacity_value, 1, 2147483647));
    Index capacity = capacity_value;
    loom::assume(loom::predicate::ge(input_value, 0) &&
                 loom::predicate::lt(input_value, capacity));
    Index input = input_value;
    Offset origin{0};
    auto inputs_i32 = loom::buffer::cast<int>(inputs);
    auto records = loom::buffer::view<loom::type::dynamic, 8>(
        inputs_i32, origin, loom::type::indices{capacity});
    int word = loom::view::load(records, input, Index{1});
    feature = loom::offset::cast(word);
  }
  return feature;
}
