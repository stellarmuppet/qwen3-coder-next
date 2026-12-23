// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Paged/contiguous KV position mapping shared by sequence and attention code.

#include "../motif.h"

using Index = loom::type::index;
using Offset = loom::type::offset;
using Bytes = loom::type::buffer<unsigned char>;

// A zero physical capacity selects contiguous addressing for the independent
// dense kernels. Paged callers provide a resident map and a multiple-of-64
// physical extent. Logical positions still own RoPE and causal masking.
[[loom::symbol("sequence.kv_position_64"), loom::inline]]
Index sequence_kv_position_64(Index logical_capacity, Bytes map,
                              Offset map_origin, Index position,
                              Index pool_capacity) {
  Index c0{0};
  bool paged = pool_capacity != c0;
  Index physical = position;
  if (paged) {
    Index c63{63};
    Index c64{64};
    Index padded_capacity = logical_capacity + c63;
    Index map_count = padded_capacity / c64;
    Index block_count = pool_capacity / c64;
    Index logical_block = position / c64;
    Index within_block = position % c64;
    auto metadata =
        loom::buffer::assume::memory_space<loom::memory_space::constant>(map);
    auto entries_i32 = loom::buffer::cast<int>(metadata);
    auto entries = loom::buffer::view<loom::type::dynamic>(
        entries_i32, map_origin, loom::type::indices{map_count});
    int block_word = loom::view::load(entries, logical_block);
    Index block_value = loom::index::cast(block_word);
    loom::assume(loom::predicate::ge(block_value, 0) &&
                 loom::predicate::lt(block_value, block_count));
    Index block = block_value;
    Index block_begin = block * c64;
    Index token = block_begin + within_block;
    physical = token;
  }
  return physical;
}
