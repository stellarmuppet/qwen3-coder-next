// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Packed token ownership and physical cache addressing.

#include "../service.h"

struct TokenBinding {
  Index position;
  Index row;
  Index begin;
  Index first;
};

struct RowState {
  Offset reader;
  Offset writer;
};

static loom::kernel::configuration configure_map_tokens(bool neural_enabled) {
  auto spans = flash_next_span_capacity;
  Index workers = loom::index::min(spans, Index{16});
  Index active = neural_enabled ? workers : Index{0};
  return {{loom::index::cast<unsigned>(active), 1u, 1u}, {128u, 1u, 1u}};
}

[[loom::kernel(configure_map_tokens),
  loom::symbol("flash_next_map_tokens")]]
void flash_next_map_tokens(Bytes epoch, Bytes mapping) {
  Index first = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index count = read_epoch_span_count(epoch);
  auto tokens = flash_next_token_count;
  auto epoch_i32 = loom::buffer::cast<int>(epoch);
  auto mapping_i32 = loom::buffer::cast<int>(mapping);
  auto outputs = loom::buffer::view<loom::type::dynamic, 4>(
      mapping_i32, loom::type::indices{tokens});
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  for (Index span = first; span < count; span = span + workers) {
    Index s = span;
    loom::assume(loom::predicate::range(s, 0, count));
    Offset record_origin =
        Offset{12} + loom::index::scale(s, Offset{24});
    auto record = loom::buffer::view<6>(epoch_i32, record_origin, {});
    int length_word = loom::view::load(record, Index{0});
    int position_word = loom::view::load(record, Index{1});
    int begin_word = loom::view::load(record, Index{2});
    int row_word = loom::view::load(record, Index{3});
    int source_word = loom::view::load(record, Index{4});
    Index length_value = loom::index::cast(length_word);
    Index length = length_value;
    loom::assume(loom::predicate::range(length, 1, tokens));
    Index begin_value = loom::index::cast(begin_word);
    Index begin = begin_value;
    loom::assume(loom::predicate::range(begin, 0, 32767));
    loom::assume(loom::predicate::lt(begin, tokens));
    for (Index relative = thread; relative < length;
         relative = relative + Index{128}) {
      Index rel = relative;
      loom::assume(loom::predicate::range(rel, 0, length));
      int relative_word = loom::index::cast<int>(rel);
      int position = position_word + relative_word;
      int source = source_word + relative_word;
      Index token_value = begin + rel;
      Index token = token_value;
      loom::assume(loom::predicate::range(token, 0, 32767));
      loom::assume(loom::predicate::lt(token, tokens));
      loom::view::store(position, outputs, token, Index{0});
      loom::view::store(row_word, outputs, token, Index{1});
      loom::view::store(begin_word, outputs, token, Index{2});
      loom::view::store(source, outputs, token, Index{3});
    }
  }
}

[[loom::symbol("flash_next_token_binding")]]
TokenBinding flash_next_token_binding(Bytes mapping, Index token_arg) {
  auto tokens = flash_next_token_count;
  auto capacity = flash_next_context_capacity;
  Index token = token_arg;
  loom::assume(loom::predicate::range(token, 0, 32767));
  loom::assume(loom::predicate::lt(token, tokens));
  auto mapping_i32 = loom::buffer::cast<int>(mapping);
  auto view = loom::buffer::view<loom::type::dynamic, 4>(
      mapping_i32, loom::type::indices{tokens});
  int position_word = loom::view::load(view, token, Index{0});
  int row_word = loom::view::load(view, token, Index{1});
  int begin_word = loom::view::load(view, token, Index{2});
  Index position_value = loom::index::cast(position_word);
  Index position = position_value;
  loom::assume(loom::predicate::range(position, 0, 262143));
  loom::assume(loom::predicate::lt(position, capacity));
  Index row_value = loom::index::cast(row_word);
  Index row = row_value;
  loom::assume(loom::predicate::range(row, 0, 2147483647));
  Index begin_value = loom::index::cast(begin_word);
  Index begin = begin_value;
  loom::assume(loom::predicate::range(begin, 0, 32767));
  loom::assume(loom::predicate::lt(begin, tokens));
  Index relative = token - begin;
  Index first_value = position - relative;
  Index first = first_value;
  loom::assume(loom::predicate::range(first, 0, 262143));
  loom::assume(loom::predicate::lt(first, capacity));
  return {position, row, begin, first};
}

[[loom::symbol("flash_next_token_rotary")]]
Index flash_next_token_rotary(Bytes mapping, Index token_arg) {
  auto tokens = flash_next_token_count;
  Index token = token_arg;
  loom::assume(loom::predicate::ge(token, 0));
  loom::assume(loom::predicate::lt(token, tokens));
  auto mapping_i32 = loom::buffer::cast<int>(mapping);
  auto view = loom::buffer::view<loom::type::dynamic, 4>(
      mapping_i32, loom::type::indices{tokens});
  int word = loom::view::load(view, token, Index{3});
  return loom::index::cast(word);
}

[[loom::symbol("flash_next_input_coordinate")]]
Index flash_next_input_coordinate(Index mixed, bool remapped,
                                 Index source_capacity, Index origin_capacity,
                                 Index begin, Index relative, Index linear,
                                 Index lane, Bytes inputs, Bytes origins) {
  if (mixed == Index{0}) {
    return linear;
  }
  Index source_begin = begin;
  if (remapped) {
    auto capacity = origin_capacity;
    loom::assume(loom::predicate::range(capacity, 1, 32768));
    Index slot = begin;
    loom::assume(loom::predicate::ge(slot, 0));
    loom::assume(loom::predicate::lt(slot, capacity));
    auto origins_i32 = loom::buffer::cast<int>(origins);
    auto view = loom::buffer::view<loom::type::dynamic>(
        origins_i32, loom::type::indices{capacity});
    int word = loom::view::load(view, slot);
    source_begin = loom::index::cast(word);
  }
  Index record = source_begin + relative;
  int linear_word = loom::index::cast<int>(linear);
  int word = qwen38_input_position(mixed, source_capacity, inputs, record,
                                   lane, linear_word);
  return loom::index::cast(word);
}

[[loom::symbol("flash_next_token_coordinate")]]
Index flash_next_token_coordinate(Index mixed, bool remapped,
                                 Index source_capacity, Index origin_capacity,
                                 Bytes mapping, Bytes inputs, Bytes origins,
                                 Index token_arg, Index lane) {
  auto tokens = flash_next_token_count;
  Index token = token_arg;
  loom::assume(loom::predicate::ge(token, 0));
  loom::assume(loom::predicate::lt(token, tokens));
  auto mapping_i32 = loom::buffer::cast<int>(mapping);
  auto view = loom::buffer::view<loom::type::dynamic, 4>(
      mapping_i32, loom::type::indices{tokens});
  int begin_word = loom::view::load(view, token, Index{2});
  Index begin = loom::index::cast(begin_word);
  Index relative = token - begin;
  Index linear = flash_next_token_rotary(mapping, token);
  return flash_next_input_coordinate(mixed, remapped, source_capacity,
                                     origin_capacity, begin, relative, linear,
                                     lane, inputs, origins);
}

[[loom::symbol("flash_next_physical_token")]]
Index flash_next_physical_token(Bytes rows, Index row, Index position_arg) {
  auto capacity = flash_next_context_capacity;
  auto pool = flash_next_pool_capacity;
  Index position = position_arg;
  loom::assume(loom::predicate::range(position, 0, 262143));
  loom::assume(loom::predicate::lt(position, capacity));
  Offset row_origin = qwen38_row_kv_map_origin(rows, row);
  return qwen38_kv_position(capacity, rows, row_origin, position, pool);
}

[[loom::symbol("flash_next_cache_origin")]]
Offset flash_next_cache_origin(Bytes rows, Index row, Offset plane_origin) {
  Offset origin = loom::index::scale(row, Offset{40});
  auto rows_i64 = loom::buffer::cast<long long>(rows);
  auto table = loom::buffer::view<5>(rows_i64, origin, {});
  long long base_word = loom::view::load(table, Index{2});
  long long base_value = base_word;
  loom::assume(
      loom::predicate::range(base_value, 0, 9223372036854775807LL));
  Offset base = loom::offset::cast(base_value);
  return base + plane_origin;
}

[[loom::symbol("flash_next_lookup_history_origin")]]
Offset flash_next_lookup_history_origin(Bytes rows, Index row) {
  auto pool = flash_next_pool_capacity;
  Offset plane = loom::index::scale(pool, Offset{2112});
  return flash_next_cache_origin(rows, row, plane);
}

[[loom::symbol("flash_next_row_state")]]
RowState flash_next_row_state(Bytes rows, Index row, Index position,
                              Offset layer_origin) {
  Offset origin = loom::index::scale(row, Offset{40});
  auto rows_i64 = loom::buffer::cast<long long>(rows);
  auto table = loom::buffer::view<5>(rows_i64, origin, {});
  long long anchor_word = loom::view::load(table, Index{0});
  long long writer_word = loom::view::load(table, Index{1});
  long long frontier = loom::view::load(table, Index{3});
  long long position_word = loom::index::cast<long long>(position);
  bool first = position_word == frontier;
  long long reader_word = first ? anchor_word : writer_word;
  long long reader_value = reader_word;
  loom::assume(
      loom::predicate::range(reader_value, 0, 9223372036854775807LL));
  long long writer_value = writer_word;
  loom::assume(
      loom::predicate::range(writer_value, 0, 9223372036854775807LL));
  Offset reader_base = loom::offset::cast(reader_value);
  Offset writer_base = loom::offset::cast(writer_value);
  return {reader_base + layer_origin, writer_base + layer_origin};
}
