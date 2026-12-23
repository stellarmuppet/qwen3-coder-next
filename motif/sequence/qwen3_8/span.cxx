// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3.8 packed epoch descriptor and retained-state binding helpers.

#include "../../motif.h"

using Index = loom::type::index;
using Offset = loom::type::offset;
using Bytes = loom::type::buffer<unsigned char>;

[[loom::inline]]
Offset qwen38_row_kv_map_origin(Bytes rows, Index row) {
  Offset record_bytes{40};
  Offset record_origin = loom::index::scale(row, record_bytes);
  auto metadata =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(rows);
  auto rows_i64 = loom::buffer::cast<long long>(metadata);
  auto entry = loom::buffer::view<5>(rows_i64, record_origin, {});
  long long origin_word = loom::view::load(entry, Index{4});
  loom::assume(loom::predicate::range(origin_word, 0LL,
                                      9223372036854775807LL) &&
               loom::predicate::multiple_of(origin_word, 4));
  long long nonnegative = origin_word;
  return loom::offset::cast(nonnegative);
}

[[loom::inline]]
Index qwen38_kv_position(Index logical_capacity, Bytes map, Offset map_origin,
                         Index position, Index pool_capacity) {
  return sequence_kv_position_64(logical_capacity, map, map_origin, position,
                                 pool_capacity);
}

[[loom::readonly, loom::inline]]
Index qwen38_span_count(Bytes epoch) {
  Offset origin{0};
  Index span_count_index{1};
  auto metadata =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(epoch);
  auto epoch_i32 = loom::buffer::cast<int>(metadata);
  auto header = loom::buffer::view<3>(epoch_i32, origin, {});
  int count_word = loom::view::load(header, span_count_index);
  Index count_value = loom::index::cast(count_word);
  loom::assume(loom::predicate::range(count_value, 0, 2147483647));
  return count_value;
}

[[loom::inline]]
bool qwen38_span_active(Bytes epoch, Index span) {
  Index count = qwen38_span_count(epoch);
  return loom::index::ult(span, count);
}

// Counts only this descriptor's rows. Accepted spans can retain gaps in packed
// storage, so the epoch's token extent cannot replace this count.
[[loom::inline]]
Index qwen38_span_token_count(Bytes epoch, Offset control_origin) {
  auto metadata =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(epoch);
  auto epoch_i32 = loom::buffer::cast<int>(metadata);
  auto control = loom::buffer::view<1>(epoch_i32, control_origin, {});
  int count_word = loom::view::load(control, Index{0});
  Index count_value = loom::index::cast(count_word);
  loom::assume(loom::predicate::range(count_value, 0, 2147483647));
  return count_value;
}

// Bound the complete grid, including the feature/stream groups within a row.
[[loom::pure, loom::inline]]
Index qwen38_row_workers(Index capacity, Index groups_per_row, Index units) {
  Index groups_per_unit{32};
  Index max_units{256};
  Index bounded_units = loom::index::min(units, max_units);
  Index budget = bounded_units * groups_per_unit;
  Index c1{1};
  Index available = budget / groups_per_row;
  Index row_budget = loom::index::max(available, c1);
  return loom::index::min(capacity, row_budget);
}

// Bounds the complete head/row/span grid by a caller-owned deployment budget.
[[loom::pure, loom::inline]]
SpanWorkersResult qwen38_span_workers(Index token_extent,
                                      Index span_capacity, Index heads,
                                      Index budget) {
  Index minimum_divisor{1};
  Index head_budget = budget / heads;
  Index workers = loom::index::min(token_extent, head_budget);
  Index span_workers = loom::index::min(span_capacity, workers);
  Index span_divisor = loom::index::max(span_workers, minimum_divisor);
  Index row_workers = workers / span_divisor;
  return {row_workers, span_workers};
}

[[loom::inline]]
int qwen38_span_source_position(Bytes epoch, Index span) {
  Offset header_bytes{12};
  Offset span_bytes{24};
  Index source_index{4};
  Offset relative_origin = loom::index::scale(span, span_bytes);
  Offset control_origin = header_bytes + relative_origin;
  auto metadata =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(epoch);
  auto epoch_i32 = loom::buffer::cast<int>(metadata);
  auto descriptor = loom::buffer::view<6>(epoch_i32, control_origin, {});
  return loom::view::load(descriptor, source_index);
}

// The returned control origin addresses the count/position pair used by the
// ordinary single-span kernels.
[[loom::inline]]
SpanBindingResult qwen38_span_binding(Bytes epoch, Index span) {
  Offset header_bytes{12};
  Offset span_bytes{24};
  Offset relative_origin = loom::index::scale(span, span_bytes);
  Offset control_origin = header_bytes + relative_origin;
  auto metadata =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(epoch);
  auto epoch_i32 = loom::buffer::cast<int>(metadata);
  auto descriptor = loom::buffer::view<6>(epoch_i32, control_origin, {});
  Index begin_index{2};
  Index row_index{3};
  int begin_word = loom::view::load(descriptor, begin_index);
  int row_word = loom::view::load(descriptor, row_index);
  Index begin_value = loom::index::cast(begin_word);
  Index row_value = loom::index::cast(row_word);
  loom::assume(loom::predicate::range(begin_value, 0, 2147483647));
  loom::assume(loom::predicate::range(row_value, 0, 2147483647));
  return {control_origin, begin_value, row_value};
}

// Returns the anchor, writer, and whether this span starts at the fork.
[[loom::inline]]
RowGdnBindingResult qwen38_row_gdn_binding(Bytes epoch, Offset control_origin,
                                           Bytes rows, Index row,
                                           Offset layer_origin) {
  Offset row_bytes{40};
  Offset table_origin = loom::index::scale(row, row_bytes);
  auto metadata =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(rows);
  auto rows_i64 = loom::buffer::cast<long long>(metadata);
  auto entry = loom::buffer::view<5>(rows_i64, table_origin, {});
  Index anchor_index{0};
  Index write_index{1};
  Index frontier_index{3};
  long long anchor_word = loom::view::load(entry, anchor_index);
  long long write_word = loom::view::load(entry, write_index);
  long long frontier = loom::view::load(entry, frontier_index);
  auto controls =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(epoch);
  auto epoch_i32 = loom::buffer::cast<int>(controls);
  auto control = loom::buffer::view<6>(epoch_i32, control_origin, {});
  int position_word = loom::view::load(control, write_index);
  long long position = static_cast<unsigned int>(position_word);
  bool first_advance = position == frontier;
  loom::assume(loom::predicate::range(anchor_word, 0LL,
                                      9223372036854775807LL));
  loom::assume(loom::predicate::range(write_word, 0LL,
                                      9223372036854775807LL));
  long long read_value = anchor_word;
  long long write_value = write_word;
  Offset read_base = loom::offset::cast(read_value);
  Offset write_base = loom::offset::cast(write_value);
  Offset read = read_base + layer_origin;
  Offset write = write_base + layer_origin;
  return {read, write, first_advance};
}

// Locates one attention layer's token-major K/V planes.
[[loom::inline]]
Offset qwen38_row_kv_origin(Bytes rows, Index row, Offset layer_origin) {
  Offset row_bytes{40};
  Offset table_origin = loom::index::scale(row, row_bytes);
  auto metadata =
      loom::buffer::assume::memory_space<loom::memory_space::constant>(rows);
  auto rows_i64 = loom::buffer::cast<long long>(metadata);
  auto entry = loom::buffer::view<5>(rows_i64, table_origin, {});
  Index kv_index{2};
  long long origin_word = loom::view::load(entry, kv_index);
  loom::assume(loom::predicate::range(origin_word, 0LL,
                                      9223372036854775807LL) &&
               loom::predicate::multiple_of(origin_word, 256));
  long long nonnegative_origin = origin_word;
  Offset row_origin = loom::offset::cast(nonnegative_origin);
  loom::assume(loom::predicate::multiple_of(layer_origin, 256ULL));
  Offset aligned_layer_origin = layer_origin;
  return row_origin + aligned_layer_origin;
}
