// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3.8 text-service media encoding into the shared sequence packet.
// Host image plans carry validated within-image feature indices and geometry.
// Each span descriptor names its eight-word records within the packet.

#include "../service.h"

// A mixed input record is eight u32 words: token ID, device feature offset,
// temporal/height/width rotary coordinates, following source frontier, and two
// reserved words. Zero feature offset selects the ordinary embedding table.
// Feature offsets are absolute within the immutable invocation packet, so
// continuation compaction moves records without moving their projected rows.
// Ordinary epochs retain their four-byte token array.

// A row-major rectangular grid advances the source frontier to one past the
// maximum consumed coordinate. Its width comes from the source-owned image
// metadata. The complete-image row index recovers the same base across epoch
// boundaries, including tall grids whose later rows advance the frontier again.
static int image_source_frontier(int consumed, int width) {
  unsigned consumed_u = static_cast<unsigned>(consumed);
  unsigned width_u = static_cast<unsigned>(width);
  unsigned bias = width_u - 1u;
  unsigned rounded = consumed_u + bias;
  unsigned height_frontier = rounded / width_u;
  unsigned width_frontier =
      consumed_u < width_u ? consumed_u : width_u;
  unsigned frontier = height_frontier > width_frontier ? height_frontier
                                                       : width_frontier;
  return static_cast<int>(frontier);
}

[[loom::symbol("encode_media_plan")]]
void encode_media_plan(Bytes plan, Bytes inputs, Bytes media_plan,
                       Index media_begin, Index media_end_value, Index count,
                       Index first, Bytes metadata, Offset metadata_origin,
                       Bytes tokens) {
  Offset origin{0};
  Index c0{0};
  Index c1{1};
  Offset descriptor_origin{12};
  Index plan_length = loom::index::cast(loom::buffer::length(plan));
  Index plan_stride{36};
  Index plan_capacity = plan_length / plan_stride;
  Index capacity =
      packet_capacity_from_bytes(loom::buffer::length(metadata));
  Index input_length = loom::index::cast(loom::buffer::length(inputs));
  Index word_bytes{4};
  Index input_capacity = input_length / word_bytes;
  Index token_length = loom::index::cast(loom::buffer::length(tokens));
  Index record_stride{32};
  Index record_capacity = token_length / record_stride;
  Offset media_bytes = loom::buffer::length(media_plan);
  Index media_length = loom::index::cast(media_bytes);
  Index media_stride{28};
  Index media_capacity = media_length / media_stride;
  loom::assume(loom::predicate::range(media_end_value, 0, media_capacity));
  Index media_end = media_end_value;
  Offset image_metadata_bytes{8};
  Offset last_image_metadata = media_bytes - image_metadata_bytes;

  auto plan_i32 = loom::buffer::cast<int>(plan);
  auto requests = loom::buffer::view<loom::type::dynamic, 9>(
      plan_i32, loom::type::indices{plan_capacity});
  auto metadata_i32 = loom::buffer::cast<int>(metadata);
  auto first_descriptors = loom::buffer::view<loom::type::dynamic, 6>(
      metadata_i32, descriptor_origin, loom::type::indices{capacity});
  Offset span_origin = metadata_origin + descriptor_origin;
  auto descriptors = loom::buffer::view<loom::type::dynamic, 6>(
      metadata_i32, span_origin, loom::type::indices{count});
  auto inputs_i32 = loom::buffer::cast<int>(inputs);
  auto ids = loom::buffer::view<loom::type::dynamic>(
      inputs_i32, origin, loom::type::indices{input_capacity});
  auto media_plan_i32 = loom::buffer::cast<int>(media_plan);
  auto media = loom::buffer::view<loom::type::dynamic, 7>(
      media_plan_i32, origin, loom::type::indices{media_end});
  auto tokens_i32 = loom::buffer::cast<int>(tokens);
  auto records = loom::buffer::view<loom::type::dynamic, 8>(
      tokens_i32, origin, loom::type::indices{record_capacity});

  int token_placeholder = 0;
  int position_step = 1;
  int merged_patch = 32;
  bool primary = first == c0;

  Index media_cursor = media_begin;
  for (Index span = c0; span < count; span = span + c1) {
    Index plan_index_value = first + span;
    loom::assume(loom::predicate::ge(plan_index_value, 0) &&
                 loom::predicate::lt(plan_index_value, plan_capacity));
    Index plan_index = plan_index_value;
    int length_word = loom::view::load(descriptors, span, Index{0});
    int begin_word = loom::view::load(descriptors, span, Index{2});
    Index begin = loom::index::cast(begin_word);
    int input_begin = loom::view::load(requests, plan_index, Index{4});
    int input_count = loom::view::load(requests, plan_index, Index{5});
    int source_position;
    if (primary) {
      source_position = loom::view::load(requests, plan_index, Index{2});
    } else {
      // A known continuation follows the complete first span. Speculative
      // acceptance replaces its provisional coordinates on the device.
      int first_word = loom::view::load(requests, plan_index, Index{8});
      Index first_value = loom::index::cast(first_word);
      loom::assume(loom::predicate::ge(first_value, 0) &&
                   loom::predicate::lt(first_value, capacity));
      Index first_span = first_value;
      int first_begin =
          loom::view::load(first_descriptors, first_span, Index{2});
      int first_length =
          loom::view::load(first_descriptors, first_span, Index{0});
      int first_end = first_begin + first_length;
      int last_word = first_end - position_step;
      Index last_value = loom::index::cast(last_word);
      loom::assume(loom::predicate::ge(last_value, 0) &&
                   loom::predicate::lt(last_value, record_capacity));
      Index last = last_value;
      source_position = loom::view::load(records, last, Index{5});
    }
    Index length_value = loom::index::cast(length_word);
    loom::assume(loom::predicate::range(length_value, 1, capacity));
    Index length = length_value;
    int source = source_position;
    for (Index relative = c0; relative < length; relative = relative + c1) {
      int relative_word = loom::index::cast<int>(relative);
      Index record_value = begin + relative;
      loom::assume(loom::predicate::ge(record_value, 0) &&
                   loom::predicate::lt(record_value, record_capacity));
      Index record = record_value;
      // Every live record is initialized, including feature/reserved words.
      loom::view::store(token_placeholder, records, record, Index{1});
      loom::view::store(token_placeholder, records, record, Index{6});
      loom::view::store(token_placeholder, records, record, Index{7});
      bool known =
          static_cast<unsigned>(relative_word) <
          static_cast<unsigned>(input_count);
      int id = token_placeholder;
      if (known) {
        int input_word = input_begin + relative_word;
        Index input_value = loom::index::cast(input_word);
        loom::assume(loom::predicate::ge(input_value, 0) &&
                     loom::predicate::lt(input_value, input_capacity));
        Index input = input_value;
        id = loom::view::load(ids, input);
      }
      loom::view::store(id, records, record, Index{0});
      bool has_media = media_cursor < media_end;
      bool is_media = false;
      if (has_media) {
        loom::assume(loom::predicate::ge(media_cursor, 0) &&
                     loom::predicate::lt(media_cursor, media_end));
        int owner = loom::view::load(media, media_cursor, Index{0});
        int media_offset = loom::view::load(media, media_cursor, Index{1});
        int plan_word = loom::index::cast<int>(plan_index);
        bool same_span = owner == plan_word;
        bool same_input = media_offset == relative_word;
        is_media = same_span && same_input;
      }
      int following;
      if (is_media) {
        loom::assume(loom::predicate::ge(media_cursor, 0) &&
                     loom::predicate::lt(media_cursor, media_end));
        int feature_offset =
            loom::view::load(media, media_cursor, Index{2});
        int feature_index = loom::view::load(media, media_cursor, Index{6});
        int image_metadata_word =
            loom::view::load(media, media_cursor, Index{4});
        Offset image_metadata_offset_value = loom::offset::cast(image_metadata_word);
        loom::assume(loom::predicate::ge(image_metadata_offset_value, 0) &&
                     loom::predicate::le(image_metadata_offset_value,
                                         last_image_metadata));
        Offset image_metadata_offset = image_metadata_offset_value;
        auto image_metadata = loom::buffer::view<2>(
            media_plan_i32, image_metadata_offset, {});
        int image_width = loom::view::load(image_metadata, Index{0});
        unsigned width_u = static_cast<unsigned>(image_width);
        unsigned patch_u = static_cast<unsigned>(merged_patch);
        unsigned feature_u = static_cast<unsigned>(feature_index);
        unsigned grid_extent = width_u / patch_u;
        int prefix_extent = image_source_frontier(feature_index,
                                                  static_cast<int>(grid_extent));
        int base = source - prefix_extent;
        unsigned height = feature_u / grid_extent;
        unsigned width = feature_u % grid_extent;
        int height_position = base + static_cast<int>(height);
        int width_position = base + static_cast<int>(width);
        int consumed = feature_index + position_step;
        int suffix_extent = image_source_frontier(
            consumed, static_cast<int>(grid_extent));
        int advance = suffix_extent - prefix_extent;
        following = source + advance;
        loom::view::store(feature_offset, records, record, Index{1});
        loom::view::store(base, records, record, Index{2});
        loom::view::store(height_position, records, record, Index{3});
        loom::view::store(width_position, records, record, Index{4});
        media_cursor = media_cursor + c1;
      } else {
        loom::view::store(source, records, record, Index{2});
        loom::view::store(source, records, record, Index{3});
        loom::view::store(source, records, record, Index{4});
        following = source + position_step;
      }
      loom::view::store(following, records, record, Index{5});
      source = following;
    }
  }
}

// Media-bearing spans are known inputs and therefore consumed in full. The
// publication pass already advanced by consumed inputs; subtract only image
// rows whose rotary frontier does not advance. Continuation records retain
// first-plan ownership even when device compaction changes result slots.
[[loom::symbol("publish_media_positions")]]
void publish_media_positions(Bytes plan, Bytes media_plan, Index count_value,
                             Bytes progress) {
  Offset origin{0};
  Index c0{0};
  Index c1{1};
  int position_step = 1;
  int merged_patch = 32;
  Index plan_length = loom::index::cast(loom::buffer::length(plan));
  Index plan_stride{36};
  Index plan_capacity = plan_length / plan_stride;
  Index progress_length =
      loom::index::cast(loom::buffer::length(progress));
  Index progress_stride{84};
  Index progress_capacity = progress_length / progress_stride;
  Offset media_bytes = loom::buffer::length(media_plan);
  Index media_length = loom::index::cast(media_bytes);
  Index media_stride{28};
  Index media_capacity = media_length / media_stride;
  loom::assume(loom::predicate::range(count_value, 0, media_capacity));
  Index count = count_value;
  Offset image_metadata_bytes{8};
  Offset last_image_metadata = media_bytes - image_metadata_bytes;

  auto plan_i32 = loom::buffer::cast<int>(plan);
  auto requests = loom::buffer::view<loom::type::dynamic, 9>(
      plan_i32, origin, loom::type::indices{plan_capacity});
  auto media_plan_i32 = loom::buffer::cast<int>(media_plan);
  auto media = loom::buffer::view<loom::type::dynamic, 7>(
      media_plan_i32, origin, loom::type::indices{count});
  auto progress_i32 = loom::buffer::cast<int>(progress);
  auto published = loom::buffer::view<loom::type::dynamic, 21>(
      progress_i32, origin, loom::type::indices{progress_capacity});

  for (Index i = c0; i < count; i = i + c1) {
    int feature_index = loom::view::load(media, i, Index{6});
    int image_metadata_word = loom::view::load(media, i, Index{4});
    Offset image_metadata_offset_value =
        loom::offset::cast(image_metadata_word);
    loom::assume(loom::predicate::ge(image_metadata_offset_value, 0) &&
                 loom::predicate::le(image_metadata_offset_value,
                                     last_image_metadata));
    Offset image_metadata_offset = image_metadata_offset_value;
    auto image_metadata =
        loom::buffer::view<2>(media_plan_i32, image_metadata_offset, {});
    int image_width = loom::view::load(image_metadata, Index{0});
    unsigned width_u = static_cast<unsigned>(image_width);
    unsigned patch_u = static_cast<unsigned>(merged_patch);
    unsigned grid_extent = width_u / patch_u;
    int prefix_extent = image_source_frontier(feature_index,
                                              static_cast<int>(grid_extent));
    int consumed = feature_index + position_step;
    int suffix_extent = image_source_frontier(
        consumed, static_cast<int>(grid_extent));
    bool compressed = prefix_extent == suffix_extent;
    if (compressed) {
      int plan_word = loom::view::load(media, i, Index{0});
      Index plan_value = loom::index::cast(plan_word);
      loom::assume(loom::predicate::range(plan_value, 0, 2147483647) &&
                   loom::predicate::lt(plan_value, plan_capacity));
      Index plan_index = plan_value;
      int first_word =
          loom::view::load(requests, plan_index, Index{8});
      Index owner = loom::index::cast(first_word);
      loom::assume(loom::predicate::range(owner, 0, 2147483647) &&
                   loom::predicate::lt(owner, progress_capacity));
      Index slot = owner;
      int position = loom::view::load(published, slot, Index{4});
      int corrected = position - position_step;
      loom::view::store(corrected, published, slot, Index{4});
    }
  }
}
