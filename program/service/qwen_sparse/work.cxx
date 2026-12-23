// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Packed epoch header, span record, and launch-worker geometry helpers.

#include "../service.h"

[[loom::readonly]] [[loom::symbol("flash_next_token_count")]]
Index read_epoch_token_count(Bytes epoch, Index capacity) {
  auto epoch_i32 = loom::buffer::cast<int>(epoch);
  auto view = loom::buffer::view<3>(epoch_i32, {});
  int word = loom::view::load(view, Index{0});
  Index value = loom::index::cast(word);
  loom::assume(loom::predicate::range(value, 0, capacity));
  return value;
}

[[loom::readonly]] [[loom::symbol("flash_next_span_count")]]
Index read_epoch_span_count(Bytes epoch) {
  auto epoch_i32 = loom::buffer::cast<int>(epoch);
  auto view = loom::buffer::view<3>(epoch_i32, {});
  int word = loom::view::load(view, Index{1});
  Index value = loom::index::cast(word);
  loom::assume(loom::predicate::range(value, 0, 2147483647));
  return value;
}

[[loom::readonly]] [[loom::symbol("flash_next_span_active")]]
bool flash_next_span_active(Bytes epoch, Index span) {
  Index count = read_epoch_span_count(epoch);
  return loom::index::ult(span, count);
}

[[loom::readonly]] [[loom::symbol("flash_next_output_count")]]
Index flash_next_output_count(Bytes epoch) {
  auto epoch_i32 = loom::buffer::cast<int>(epoch);
  auto view = loom::buffer::view<3>(epoch_i32, {});
  int word = loom::view::load(view, Index{2});
  Index value = loom::index::cast(word);
  auto capacity = flash_next_span_capacity;
  loom::assume(loom::predicate::range(value, 0, capacity));
  return value;
}

[[loom::pure]] [[loom::symbol("flash_next_span_workers")]]
Index span_worker_count(Index capacity) {
  return loom::index::min(capacity, Index{16});
}

[[loom::pure]] [[loom::symbol("flash_next_token_workers")]]
Index flash_next_token_workers(Index capacity, Index groups_per_token,
                               Index units) {
  Index bounded = loom::index::min(units, Index{256});
  Index budget = bounded * Index{32};
  Index available = budget / groups_per_token;
  Index row_budget = loom::index::max(available, Index{1});
  return loom::index::min(capacity, row_budget);
}

[[loom::readonly]] [[loom::symbol("flash_next_span_state")]]
SpanState load_span_state(Bytes epoch, Bytes rows, Index span,
                          Offset layer_origin, Index capacity) {
  Offset relative_origin = loom::index::scale(span, Offset{24});
  Offset origin = Offset{12} + relative_origin;
  auto epoch_i32 = loom::buffer::cast<int>(epoch);
  auto record = loom::buffer::view<6>(epoch_i32, origin, {});
  int length_word = loom::view::load(record, Index{0});
  int position_word = loom::view::load(record, Index{1});
  int begin_word = loom::view::load(record, Index{2});
  int row_word = loom::view::load(record, Index{3});
  Index length_value = loom::index::cast(length_word);
  Index length = length_value;
  loom::assume(loom::predicate::range(length, 1, capacity));
  Index begin_value = loom::index::cast(begin_word);
  Index begin = begin_value;
  loom::assume(loom::predicate::range(begin, 0, capacity));
  Index end_value = begin + length;
  Index end = end_value;
  loom::assume(loom::predicate::range(end, 1, capacity));
  Index row_value = loom::index::cast(row_word);
  Index row = row_value;
  loom::assume(loom::predicate::range(row, 0, 2147483647));
  Offset row_origin = loom::index::scale(row, Offset{40});
  auto rows_i64 = loom::buffer::cast<long long>(rows);
  auto entry = loom::buffer::view<5>(rows_i64, row_origin, {});
  long long anchor_word = loom::view::load(entry, Index{0});
  long long writer_word = loom::view::load(entry, Index{1});
  long long frontier = loom::view::load(entry, Index{3});
  long long position = static_cast<unsigned int>(position_word);
  bool first = position == frontier;
  long long reader_word = first ? anchor_word : writer_word;
  long long reader_value = reader_word;
  loom::assume(
      loom::predicate::range(reader_value, 0, 9223372036854775807LL));
  long long writer_value = writer_word;
  loom::assume(
      loom::predicate::range(writer_value, 0, 9223372036854775807LL));
  Offset reader_base = loom::offset::cast(reader_value);
  Offset writer_base = loom::offset::cast(writer_value);
  return {begin, end, position == 0, reader_base + layer_origin,
          writer_base + layer_origin};
}

[[loom::pure]] [[loom::symbol("flash_next_output_capacity")]]
Index flash_next_output_capacity() {
  auto spans = flash_next_span_capacity;
  auto width = flash_next_verification_width;
  bool ordinary = width == Index{0};
  Index outputs = ordinary ? Index{1} : width;
  Index count = spans * outputs;
  auto tokens = flash_next_token_count;
  bool smaller = loom::index::ult(count, tokens);
  return smaller ? count : tokens;
}

[[loom::pure]] [[loom::symbol("flash_next_capture_shape")]]
CaptureShape capture_shape() {
  auto tokens = flash_next_token_count;
  Index outputs = flash_next_output_capacity();
  Index minimum = loom::index::min(tokens, Index{15});
  Index capacity = loom::index::max(outputs, minimum);
  auto mode = flash_next_dot_packet;
  bool general = mode == Index{0};
  bool smaller = loom::index::ult(capacity, tokens);
  return {capacity, general && smaller};
}

[[loom::pure]] [[loom::symbol("flash_next_finish_capacity")]]
Index flash_next_finish_capacity() {
  auto spans = flash_next_span_capacity;
  auto tokens = flash_next_token_count;
  Index rows = spans * Index{4};
  return loom::index::min(rows, tokens);
}

[[loom::pure]] [[loom::symbol("flash_next_draft_cohorts")]]
Index flash_next_draft_cohorts(Index capacity) {
  return (capacity + Index{3}) / Index{4};
}

[[loom::pure]] [[loom::symbol("flash_next_draft_mode_origin")]]
Offset flash_next_draft_mode_origin(Index capacity) {
  return loom::index::scale(flash_next_draft_cohorts(capacity), Offset{4});
}

[[loom::symbol("flash_next_span_publishes")]]
bool span_publishes(Index verification, Bytes epoch, Index span) {
  bool publish = true;
  if (verification != Index{0}) {
    auto packet_capacity = qwen38_packet_capacity;
    Offset origin = qwen38_packet_options_origin(packet_capacity);
    auto epoch_i32 = loom::buffer::cast<int>(epoch);
    auto options = loom::buffer::view<loom::type::dynamic, 2>(
        epoch_i32, origin, loom::type::indices{packet_capacity});
    Index slot = span;
    loom::assume(loom::predicate::ge(slot, 0));
    loom::assume(loom::predicate::lt(slot, packet_capacity));
    int flag = loom::view::load(options, slot, Index{0});
    publish = flag == 0;
  }
  return publish;
}
