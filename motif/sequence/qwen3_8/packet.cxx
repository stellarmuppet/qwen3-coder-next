// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen sequence-packet byte geometry and prefix compaction.

#include "../../motif.h"

using Index = loom::type::index;
using Offset = loom::type::offset;
using Bytes = loom::type::buffer<unsigned char>;

[[loom::inline]]
Offset qwen38_packet_selection_origin(Index capacity) {
  Offset header{12};
  Offset stride{24};
  Offset bytes = loom::index::scale(capacity, stride);
  return header + bytes;
}

// Each span carries its proposal source and remaining output credit.
[[loom::inline]]
Offset qwen38_packet_options_origin(Index capacity) {
  Offset header{12};
  Offset stride{28};
  Offset bytes = loom::index::scale(capacity, stride);
  return header + bytes;
}

[[loom::inline]]
Offset qwen38_packet_eos_origin(Index capacity) {
  Offset header{12};
  Offset stride{36};
  Offset bytes = loom::index::scale(capacity, stride);
  return header + bytes;
}

[[loom::inline]]
Offset qwen38_packet_bank_bytes(Index capacity) {
  Offset fixed{16};
  Offset stride{36};
  Offset bytes = loom::index::scale(capacity, stride);
  return fixed + bytes;
}

[[loom::inline]]
Offset qwen38_packet_indices_origin(Index capacity) {
  Offset fixed{32};
  Offset stride{72};
  Offset bytes = loom::index::scale(capacity, stride);
  return fixed + bytes;
}

[[loom::inline]]
Offset qwen38_packet_policy_origin(Index capacity) {
  Offset fixed{32};
  Offset stride{76};
  Offset bytes = loom::index::scale(capacity, stride);
  return fixed + bytes;
}

[[loom::inline]]
Offset qwen38_packet_identity_origin(Index capacity) {
  Offset fixed{32};
  Offset stride{100};
  Offset bytes = loom::index::scale(capacity, stride);
  return fixed + bytes;
}

[[loom::inline]]
Offset qwen38_packet_sources_origin(Index capacity) {
  Offset fixed{32};
  Offset stride{108};
  Offset bytes = loom::index::scale(capacity, stride);
  return fixed + bytes;
}

[[loom::inline]]
Offset qwen38_packet_bytes(Index capacity) {
  Offset fixed{32};
  Offset stride{112};
  Offset bytes = loom::index::scale(capacity, stride);
  return fixed + bytes;
}

[[loom::symbol("qwen38_packet_capacity"), loom::inline]]
Index packet_capacity_from_bytes(Offset bytes) {
  Offset fixed{32};
  Index stride{112};
  Offset payload = bytes - fixed;
  Index length = loom::index::cast(payload);
  Index value = length / stride;
  loom::assume(loom::predicate::range(value, 2, 2147483646) &&
               loom::predicate::multiple_of(value, 2));
  return value;
}

// Proposal origins survive compaction independently of draft descriptors.
[[loom::pure, loom::inline]]
Offset qwen38_proposal_origin_bytes(Index capacity) {
  Offset stride{12};
  return loom::index::scale(capacity, stride);
}

// Pack shortened span prefixes after the last proposal producer retires.
[[loom::inline]]
void qwen38_packet_compact_prefix(Index mixed, Index capacity, Bytes epoch,
                                  Bytes tokens) {
  Offset origin{0};
  Offset descriptor_origin{12};
  Offset option_origin = qwen38_packet_options_origin(capacity);
  Offset selection_origin = qwen38_packet_selection_origin(capacity);
  Offset identity_origin = qwen38_packet_identity_origin(capacity);
  auto epoch_i32 = loom::buffer::cast<int>(epoch);
  auto tokens_i32 = loom::buffer::cast<int>(tokens);
  auto header = loom::buffer::view<3>(epoch_i32, origin, {});
  auto spans = loom::buffer::view<loom::type::dynamic, 6>(
      epoch_i32, descriptor_origin, loom::type::indices{capacity});
  auto options = loom::buffer::view<loom::type::dynamic, 2>(
      epoch_i32, option_origin, loom::type::indices{capacity});
  auto selected = loom::buffer::view<loom::type::dynamic>(
      epoch_i32, selection_origin, loom::type::indices{capacity});
  auto identities = loom::buffer::view<loom::type::dynamic, 2>(
      epoch_i32, identity_origin, loom::type::indices{capacity});
  Index c0{0};
  Index c1{1};
  Index c8{8};
  bool is_mixed = mixed != c0;
  Index input_words = is_mixed ? c8 : c1;
  auto inputs = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      tokens_i32, origin, loom::type::indices{capacity, input_words});
  int span_word = loom::view::load(header, Index{1});
  Index span_value = loom::index::cast(span_word);
  loom::assume(loom::predicate::range(span_value, 0, capacity));
  Index count = span_value;
  int c0_i32 = 0;
  Index cursor = c0;
  Index outputs = c0;
  for (Index span = c0; span < count; span = span + c1) {
    int length_word = loom::view::load(spans, span, Index{0});
    int begin_word = loom::view::load(spans, span, Index{2});
    int selection_word = loom::view::load(spans, span, Index{5});
    int mode = loom::view::load(options, span, Index{0});
    Index kept = loom::index::cast(length_word);
    Index begin = loom::index::cast(begin_word);
    Index selection = loom::index::cast(selection_word);
    bool known = mode == c0_i32;
    Index selection_count = known ? c1 : kept;
    bool selects = selection_word >= c0_i32;
    Index active_selections = selects ? selection_count : Index{0};
    bool move_inputs = begin != cursor;
    if (move_inputs) {
      for (Index relative = c0; relative < kept; relative = relative + c1) {
        Index from_value = begin + relative;
        Index to_value = cursor + relative;
        loom::assume(loom::predicate::range(from_value, 0, 2147483647) &&
                     loom::predicate::lt(from_value, capacity));
        loom::assume(loom::predicate::range(to_value, 0, 2147483647) &&
                     loom::predicate::lt(to_value, capacity));
        Index from = from_value;
        Index to = to_value;
        for (Index word = c0; word < input_words; word = word + c1) {
          int value = loom::view::load(inputs, from, word);
          loom::view::store(value, inputs, to, word);
        }
      }
    }
    bool move_outputs = selection != outputs;
    bool update_selections = move_inputs || move_outputs;
    if (update_selections) {
      for (Index relative = c0; relative < active_selections;
           relative = relative + c1) {
        Index from_value = selection + relative;
        Index to_value = outputs + relative;
        loom::assume(loom::predicate::range(from_value, 0, 2147483647) &&
                     loom::predicate::lt(from_value, capacity));
        loom::assume(loom::predicate::range(to_value, 0, 2147483647) &&
                     loom::predicate::lt(to_value, capacity));
        Index from = from_value;
        Index to = to_value;
        Index base = cursor + kept;
        Index first = base - active_selections;
        Index input = first + relative;
        int input_word = loom::index::cast<int>(input);
        loom::view::store(input_word, selected, to);
        if (move_outputs) {
          int owner = loom::view::load(identities, from, Index{0});
          int position = loom::view::load(identities, from, Index{1});
          loom::view::store(owner, identities, to, Index{0});
          loom::view::store(position, identities, to, Index{1});
        }
      }
    }
    int cursor_word = loom::index::cast<int>(cursor);
    int output_word = loom::index::cast<int>(outputs);
    int new_selection = selects ? output_word : selection_word;
    loom::view::store(cursor_word, spans, span, Index{2});
    loom::view::store(new_selection, spans, span, Index{5});
    Index next_cursor = cursor + kept;
    Index next_outputs = outputs + active_selections;
    cursor = next_cursor;
    outputs = next_outputs;
  }
  int token_word = loom::index::cast<int>(cursor);
  int output_word = loom::index::cast<int>(outputs);
  loom::view::store(token_word, header, Index{0});
  loom::view::store(output_word, header, Index{2});
}
