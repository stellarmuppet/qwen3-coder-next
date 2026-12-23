// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3.8 text input encoding and exact upload planning.
// The host supplies validated ownership events and first/continuation plans.
// Retained control, metadata, and token buffers belong to model preparation.
// Encoding mutates these host buffers before submission, allocates nothing,
// and returns borrowed upload descriptors valid until queued transfers retire.
// This unit never calls the runner or observes incomplete device feedback.

#include "../service.h"

using TransferTable = loom::type::view<loom::type::shape<13, 5>, long long>;

struct EncodePlanResult {
  int outputs;
  int tokens;
};

struct EncodeEpochResult {
  int outputs;
  Bytes control_state;
  long long transfer_begin;
  long long transfer_length;
};

[[loom::symbol("qwen38.transfer_bytes")]] Offset qwen38_transfer_bytes();

[[loom::symbol("encode_media_plan")]]
void encode_media_plan(Bytes plan, Bytes inputs, Bytes media_plan,
                       Index media_begin, Index media_end, Index count,
                       Index first, Bytes metadata, Offset metadata_origin,
                       Bytes tokens);

// Ownership events provide {row, read_origin, write_origin, fork_position}.
// The retained payload is source-owned; KV origins and unchanged rows survive.
[[loom::symbol("text_encode_state_v2")]]
void text_encode_state_v2(Bytes bindings, int count, Bytes origins) {
  Offset origin{0};
  Index c0{0};
  Index c1{1};
  Index length = loom::index::cast(count);
  Index origin_length =
      loom::index::cast(loom::buffer::length(origins));
  Index record_length{40};
  Index capacity = origin_length / record_length;
  auto bindings_i64 = loom::buffer::cast<long long>(bindings);
  auto records = loom::buffer::view<loom::type::dynamic, 4>(
      bindings_i64, origin, loom::type::indices{length});
  auto origins_i64 = loom::buffer::cast<long long>(origins);
  auto rows = loom::buffer::view<loom::type::dynamic, 5>(
      origins_i64, origin, loom::type::indices{capacity});
  for (Index i = c0; i < length; i = i + c1) {
    long long row_word = loom::view::load(records, i, Index{0});
    Index row_value = loom::index::cast(row_word);
    loom::assume(loom::predicate::range(row_value, 0, 2147483647) &&
                 loom::predicate::lt(row_value, capacity));
    Index row = row_value;
    long long read = loom::view::load(records, i, Index{1});
    long long write = loom::view::load(records, i, Index{2});
    long long position = loom::view::load(records, i, Index{3});
    loom::view::store(read, rows, row, Index{0});
    loom::view::store(write, rows, row, Index{1});
    loom::view::store(position, rows, row, Index{3});
  }
}

// Host plans carry {length, position, source_position, row, input_begin,
// input_count, flags, output_credit, first_span}. Flags are SELECT=1 and
// PROPOSE=2. The second plan follows the first cohort; known IDs form one
// contiguous host stream. Six-word descriptors preserve source position and
// selected output independently; neither field steals bits from the other.
static EncodePlanResult encode_plan(Bytes plan, Bytes inputs, Index count, Index first,
                       Bytes metadata, Offset metadata_origin, Bytes tokens,
                       Offset token_origin, int record_origin, bool ordinary,
                       int target_width, int neural_width) {
  Offset origin{0};
  Index c0{0};
  Index c1{1};
  Offset c4{4};
  Offset descriptor_base{12};
  Index capacity =
      packet_capacity_from_bytes(loom::buffer::length(metadata));
  Offset selection_base = qwen38_packet_selection_origin(capacity);
  Offset options_base = qwen38_packet_options_origin(capacity);
  Offset descriptor_origin = metadata_origin + descriptor_base;
  Offset selection_origin = metadata_origin + selection_base;
  Offset options_origin = metadata_origin + options_base;
  Index plan_length = loom::index::cast(loom::buffer::length(plan));
  Index plan_stride{36};
  Index plan_capacity = plan_length / plan_stride;
  auto plan_i32 = loom::buffer::cast<int>(plan);
  auto requests = loom::buffer::view<loom::type::dynamic, 9>(
      plan_i32, origin, loom::type::indices{plan_capacity});
  auto metadata_i32 = loom::buffer::cast<int>(metadata);
  auto descriptors = loom::buffer::view<loom::type::dynamic, 6>(
      metadata_i32, descriptor_origin, loom::type::indices{capacity});
  auto selections = loom::buffer::view<loom::type::dynamic>(
      metadata_i32, selection_origin, loom::type::indices{capacity});
  auto options = loom::buffer::view<loom::type::dynamic, 2>(
      metadata_i32, options_origin, loom::type::indices{capacity});
  Offset identity_origin = qwen38_packet_identity_origin(capacity);
  auto identities = loom::buffer::view<loom::type::dynamic, 2>(
      metadata_i32, identity_origin, loom::type::indices{capacity});
  bool primary = metadata_origin == origin;
  loom::assume(loom::predicate::range(count, 1, capacity));
  Index span_count = count;
  int zero32 = 0;
  int one32 = 1;
  int two32 = 2;
  int absent = -1;
  int token_count = zero32;
  int output_count = zero32;
  for (Index i = c0; i < span_count; i = i + c1) {
    Index record_value = first + i;
    loom::assume(loom::predicate::ge(record_value, 0) &&
                 loom::predicate::lt(record_value, plan_capacity));
    Index record = record_value;
    int reserved_length =
        loom::view::load(requests, record, Index{0});
    int position = loom::view::load(requests, record, Index{1});
    int source_position = loom::view::load(requests, record, Index{2});
    int row = loom::view::load(requests, record, Index{3});
    int input_begin = loom::view::load(requests, record, Index{4});
    int input_count = loom::view::load(requests, record, Index{5});
    int flags = loom::view::load(requests, record, Index{6});
    int credit = loom::view::load(requests, record, Index{7});
    int select_bits = flags & one32;
    bool selected = select_bits != zero32;
    int propose_bits = flags & two32;
    bool proposes = propose_bits != zero32;
    bool chosen = target_width != zero32;
    bool shortened = chosen && proposes;
    int length = shortened ? target_width : reserved_length;
    bool speculative = credit != zero32;
    int speculative32 = speculative ? 1 : 0;
    bool limited = neural_width != zero32;
    int draft_width = limited ? neural_width : reserved_length;
    int mode = proposes ? draft_width : speculative32;
    int selection = selected ? output_count : absent;
    loom::view::store(length, descriptors, i, Index{0});
    loom::view::store(position, descriptors, i, Index{1});
    int record_begin = record_origin + token_count;
    loom::view::store(record_begin, descriptors, i, Index{2});
    loom::view::store(row, descriptors, i, Index{3});
    loom::view::store(source_position, descriptors, i, Index{4});
    loom::view::store(selection, descriptors, i, Index{5});
    loom::view::store(mode, options, i, Index{0});
    loom::view::store(credit, options, i, Index{1});
    Index input_index = loom::index::cast(input_begin);
    Index input_extent = loom::index::cast(input_count);
    Index cursor_index = loom::index::cast(token_count);
    Offset source_offset = loom::index::scale(input_index, c4);
    Offset input_bytes = loom::index::scale(input_extent, c4);
    Offset cursor_bytes = loom::index::scale(cursor_index, c4);
    Offset target_offset = token_origin + cursor_bytes;
    if (ordinary) {
      loom::buffer::copy(inputs, source_offset, tokens, target_offset,
                         input_bytes);
      // Speculative placeholders are live; unused packet capacity is not.
      int unknown_count = length - input_count;
      Index unknown = loom::index::cast(unknown_count);
      Offset unknown_bytes = loom::index::scale(unknown, c4);
      Offset unknown_begin = target_offset + input_bytes;
      loom::buffer::fill(zero32, tokens, unknown_begin, unknown_bytes);
    }
    int end = token_count + length;
    int selected_count = speculative ? length : one32;
    int active_selections = selected ? selected_count : zero32;
    loom::assume(loom::predicate::range(active_selections, 0, 16));
    Index selection_count = loom::index::cast(active_selections);
    int selection_first = end - active_selections;
    for (Index j = c0; j < selection_count; j = j + c1) {
      int j32 = loom::index::cast<int>(j);
      int slot32 = output_count + j32;
      Index slot_value = loom::index::cast(slot32);
      loom::assume(loom::predicate::ge(slot_value, 0) &&
                   loom::predicate::lt(slot_value, capacity));
      Index slot = slot_value;
      int token = selection_first + j32;
      loom::view::store(token, selections, slot);
      if (primary) {
        int relative = token - token_count;
        int input_position = position + relative;
        int target_position = input_position + one32;
        int owner = loom::index::cast<int>(i);
        loom::view::store(owner, identities, slot, Index{0});
        loom::view::store(target_position, identities, slot, Index{1});
      }
    }
    token_count = end;
    output_count = output_count + active_selections;
  }
  auto header = loom::buffer::view<3>(metadata_i32, metadata_origin, {});
  int count32 = loom::index::cast<int>(count);
  loom::view::store(token_count, header, Index{0});
  loom::view::store(count32, header, Index{1});
  loom::view::store(output_count, header, Index{2});
  return {output_count, token_count};
}

static void epoch_transfer(TransferTable table, Index slot, long long binding,
                           long long begin, long long length) {
  loom::assume(loom::predicate::range(slot, 0, 12));
  Index entry = slot;
  loom::view::store(binding, table, entry, Index{0});
  loom::view::store(begin, table, entry, Index{1});
  loom::view::store(binding, table, entry, Index{2});
  loom::view::store(begin, table, entry, Index{3});
  loom::view::store(length, table, entry, Index{4});
}

[[loom::symbol("qwen38.epoch_transfers")]]
void qwen38_epoch_transfers(TransferTable table, Index capacity,
                            int first_count, int next_count, int first_outputs,
                            int next_outputs, int first_tokens,
                            int next_tokens, Bytes tokens, bool mixed) {
  long long metadata = 0;
  long long input = 1;
  long long word = 4;
  long long pair = 8;
  long long header = 12;
  long long descriptor = 24;
  long long record = 32;
  int c0_i32 = 0;
  bool has_next = next_count != c0_i32;
  long long first = static_cast<long long>(first_count);
  long long next = static_cast<long long>(next_count);
  long long outputs = static_cast<long long>(first_outputs);
  long long following_outputs = static_cast<long long>(next_outputs);
  long long first_descriptors = first * descriptor;
  long long first_header = header + first_descriptors;
  long long next_descriptors = next * descriptor;
  long long next_header_size = header + next_descriptors;
  long long next_header = has_next ? next_header_size : metadata;
  long long first_selections = outputs * word;
  long long next_selections = following_outputs * word;
  long long first_options = first * pair;
  long long next_options = next * pair;
  long long next_eos = has_next ? word : metadata;
  long long indices = next * word;
  long long policy_stride = 24;
  long long policies = first * policy_stride;
  long long identities = outputs * pair;
  long long stride = mixed ? record : word;
  long long first_token_count = static_cast<long long>(first_tokens);
  long long next_token_count = static_cast<long long>(next_tokens);
  long long first_length = first_token_count * stride;
  long long next_length = next_token_count * stride;
  long long token_length =
      loom::offset::cast<long long>(loom::buffer::length(tokens));
  long long planes = 2;
  long long token_plane = token_length / planes;
  long long input_next = mixed ? first_length : token_plane;
  Index slot0{0};
  long long begin0 = 0;
  epoch_transfer(table, slot0, metadata, begin0, first_header);
  Index slot1{1};
  Offset offset1 = qwen38_packet_selection_origin(capacity);
  long long begin1 = loom::offset::cast<long long>(offset1);
  epoch_transfer(table, slot1, metadata, begin1, first_selections);
  Index slot2{2};
  Offset offset2 = qwen38_packet_options_origin(capacity);
  long long begin2 = loom::offset::cast<long long>(offset2);
  epoch_transfer(table, slot2, metadata, begin2, first_options);
  Index slot3{3};
  Offset offset3 = qwen38_packet_eos_origin(capacity);
  long long begin3 = loom::offset::cast<long long>(offset3);
  epoch_transfer(table, slot3, metadata, begin3, word);
  Index slot4{4};
  Offset offset4 = qwen38_packet_bank_bytes(capacity);
  long long begin4 = loom::offset::cast<long long>(offset4);
  epoch_transfer(table, slot4, metadata, begin4, next_header);
  Index slot5{5};
  long long begin5 = begin4 + begin1;
  epoch_transfer(table, slot5, metadata, begin5, next_selections);
  Index slot6{6};
  long long begin6 = begin4 + begin2;
  epoch_transfer(table, slot6, metadata, begin6, next_options);
  Index slot7{7};
  long long begin7 = begin4 + begin3;
  epoch_transfer(table, slot7, metadata, begin7, next_eos);
  Index slot8{8};
  Offset offset8 = qwen38_packet_indices_origin(capacity);
  long long begin8 = loom::offset::cast<long long>(offset8);
  epoch_transfer(table, slot8, metadata, begin8, indices);
  Index slot9{9};
  Offset offset9 = qwen38_packet_policy_origin(capacity);
  long long begin9 = loom::offset::cast<long long>(offset9);
  epoch_transfer(table, slot9, metadata, begin9, policies);
  Index slot10{10};
  Offset offset10 = qwen38_packet_identity_origin(capacity);
  long long begin10 = loom::offset::cast<long long>(offset10);
  epoch_transfer(table, slot10, metadata, begin10, identities);
  Index slot11{11};
  epoch_transfer(table, slot11, input, begin0, first_length);
  Index slot12{12};
  epoch_transfer(table, slot12, input, input_next, next_length);
}

// All backing is cold retained storage. This transform allocates nothing and
// completes before its opaque outputs are borrowed by queued host uploads.
[[loom::symbol("text_encode_epoch_v2")]]
EncodeEpochResult text_encode_epoch_v2(
    Bytes control_state, Bytes plan, Bytes inputs, Bytes media_plan,
    int first_count, int next_count, int input_count, int first_media_count,
    int next_media_count, int first_reserved_tokens,
    int next_reserved_tokens, int eos, Bytes metadata, Bytes tokens) {
  (void)input_count;
  Offset origin{0};
  Index c0{0};
  Index c1{1};
  int zero32 = 0;
  Offset token_bytes = loom::buffer::length(tokens);
  Index capacity =
      packet_capacity_from_bytes(loom::buffer::length(metadata));
  Offset policy_source{40};
  Offset policy_target = qwen38_packet_policy_origin(capacity);
  Offset policy_stride{24};
  loom::assume(loom::predicate::range(first_count, 1, 2147483647));
  Index first = loom::index::cast(first_count);
  auto plan_i32 = loom::buffer::cast<int>(plan);
  auto requests = loom::buffer::view<loom::type::dynamic, 9>(
      plan_i32, origin, loom::type::indices{first});
  // Sampling follows the compact first cohort, not the resident directory.
  // A queued continuation retains its first-plan policy index after compaction.
  for (Index i = c0; i < first; i = i + c1) {
    int row_word = loom::view::load(requests, i, Index{3});
    Index row = loom::index::cast(row_word);
    Offset source_relative = loom::index::scale(row, policy_stride);
    Offset source_offset = policy_source + source_relative;
    Offset target_relative = loom::index::scale(i, policy_stride);
    Offset target_offset = policy_target + target_relative;
    loom::buffer::copy(control_state, source_offset, metadata, target_offset,
                       policy_stride);
  }
  int media_count = first_media_count + next_media_count;
  SpeculationChoice speculation = qwen38_speculation_choose(
      control_state, plan, first_count, next_count, media_count);
  int target_width = speculation.target_width;
  int neural_width = speculation.neural_width;
  bool ordinary = media_count == zero32;
  EncodePlanResult first_encoded = encode_plan(
      plan, inputs, first, c0, metadata, origin, tokens, origin, zero32,
      ordinary, target_width, neural_width);
  int outputs = first_encoded.outputs;
  int first_tokens = first_encoded.tokens;
  Offset eos_offset = qwen38_packet_eos_origin(capacity);
  auto metadata_i32 = loom::buffer::cast<int>(metadata);
  auto terminal = loom::buffer::view<1>(metadata_i32, eos_offset, {});
  loom::view::store(eos, terminal, Index{0});
  bool continues = next_count != zero32;
  Offset metadata_base = qwen38_packet_bank_bytes(capacity);
  int next_output_count = zero32;
  int next_token_count = zero32;
  if (continues) {
    loom::assume(loom::predicate::range(next_count, 1, 2147483647));
    Index next_value = loom::index::cast(next_count);
    loom::assume(loom::predicate::le(next_value, capacity));
    Index next = next_value;
    // Ordinary IDs use two equal retained planes. Mixed spans index one
    // contiguous record array, even if the GPU later shortens the first epoch.
    Index token_byte_count = loom::index::cast(token_bytes);
    Index plane_count{2};
    Index plane_bytes = token_byte_count / plane_count;
    Offset token_base = loom::offset::cast(plane_bytes);
    int queued_record_origin =
        ordinary ? zero32 : first_reserved_tokens;
    EncodePlanResult next_encoded = encode_plan(
        plan, inputs, next, first, metadata, metadata_base, tokens, token_base,
        queued_record_origin, ordinary, target_width, neural_width);
    next_output_count = next_encoded.outputs;
    next_token_count = next_encoded.tokens;
    Offset next_eos_offset = metadata_base + eos_offset;
    auto next_terminal =
        loom::buffer::view<1>(metadata_i32, next_eos_offset, {});
    loom::view::store(eos, next_terminal, Index{0});
    Index plan_count = first + next;
    auto all_requests = loom::buffer::view<loom::type::dynamic, 9>(
        plan_i32, origin, loom::type::indices{plan_count});
    Offset indices_origin = qwen38_packet_indices_origin(capacity);
    auto indices = loom::buffer::view<loom::type::dynamic>(
        metadata_i32, indices_origin, loom::type::indices{capacity});
    for (Index i = c0; i < next; i = i + c1) {
      Index record = first + i;
      int first_span = loom::view::load(all_requests, record, Index{8});
      loom::view::store(first_span, indices, i);
    }
  }
  bool mixed = media_count != zero32;
  if (mixed) {
    Index first_media = loom::index::cast(first_media_count);
    encode_media_plan(plan, inputs, media_plan, c0, first_media, first, c0,
                      metadata, origin, tokens);
    if (continues) {
      Index next = loom::index::cast(next_count);
      Index all_media = loom::index::cast(media_count);
      encode_media_plan(plan, inputs, media_plan, first_media, all_media, next,
                        first, metadata, metadata_base, tokens);
    }
  }
  Offset state_bytes = loom::buffer::length(control_state);
  Offset transfer_bytes = qwen38_transfer_bytes();
  Offset transfer_offset = state_bytes - transfer_bytes;
  auto state_i64 = loom::buffer::cast<long long>(control_state);
  auto table = loom::buffer::view<13, 5>(state_i64, transfer_offset, {});
  qwen38_epoch_transfers(table, capacity, first_count, next_count, outputs,
                         next_output_count, first_tokens, next_token_count,
                         tokens, mixed);
  long long transfer_begin = loom::offset::cast<long long>(transfer_offset);
  long long transfer_length = loom::offset::cast<long long>(transfer_bytes);
  return {outputs, control_state, transfer_begin, transfer_length};
}
