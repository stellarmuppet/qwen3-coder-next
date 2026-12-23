// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Device-side speculative capture and retained-history commit. Span
// publication distinguishes known and speculative work; accepted-prefix
// descriptors select stable capture slots without copying the captured
// payload.

#include "../service.h"

#include <loomcxx/command.h>
#include <loomcxx/vector.h>

#include <stdfloat>

using Int8x4 = signed char __attribute__((ext_vector_type(4)));
using BFloat4 = std::bfloat16_t __attribute__((ext_vector_type(4)));

LOOM_DEVICE LOOM_TEMPLATE_DECL("flash_next.capture_rows")
void capture_rows_apply(bool token_ids, Index source_capacity, Index width,
                        Offset row_bytes, Bytes epoch, Bytes input,
                        Bytes capture, Offset capture_origin);

static LOOM_INLINE CaptureShape local_capture_shape() {
  Index spans = flash_next_span_capacity;
  Index width = flash_next_verification_width;
  Index outputs = width == Index{0} ? Index{1} : width;
  Index count = spans * outputs;
  Index tokens = flash_next_token_count;
  bool smaller = loom::index::ult(count, tokens);
  Index output_capacity = smaller ? count : tokens;
  Index minimum = loom::index::min(tokens, Index{15});
  Index capacity = loom::index::max(output_capacity, minimum);
  Index mode = flash_next_dot_packet;
  bool general = mode == Index{0};
  bool compact = general && loom::index::ult(capacity, tokens);
  return {capacity, compact};
}

// A projection can write through to replay when its input offsets fit the
// reserved planes. Otherwise one layer of temporary storage serves the
// whole prompt. Only speculative spans copy their inputs out of that layer.
LOOM_TEMPLATE_DEF(capture_storage)
CaptureStorageResult capture_storage_body(Bytes capture, Offset prefix,
                                          Offset stride) {
  Index width = flash_next_verification_width;
  Index c0{0};
  bool ordinary = width == c0;
  CaptureShape shape = local_capture_shape();
  Index capacity = shape.capacity;
  bool compact = shape.compact;
  bool temporary = ordinary || compact;
  Bytes storage;
  Offset origin{0};
  Index rows{0};
  bool copy = false;
  if (temporary) {
    Index packet = flash_next_token_count;
    Offset bytes = loom::index::scale(packet, stride);
    auto* scratch =
        loom::buffer::alloca<loom::memory_space::global, 256>(bytes);
    storage = loom::buffer::root(scratch);
    origin = Offset{0};
    rows = packet;
    copy = width != c0;
  } else {
    Offset base = loom::index::scale(capacity, prefix);
    storage = capture;
    origin = base;
    rows = capacity;
    copy = false;
  }
  return {storage, origin, rows, copy};
}

// Acceptance replays only speculative spans. Compact capture indexes their
// inputs by prediction slot and leaves gaps from known outputs untouched.
LOOM_TEMPLATE_DEF(capture_rows_apply)
LOOM_DEVICE void capture_rows_body(bool token_ids, Index source_capacity_value,
                                   Index width_value, Offset row_bytes_value,
                                   Bytes epoch, Bytes input, Bytes capture,
                                   Offset capture_origin) {
  loom::assume(loom::predicate::range(source_capacity_value, 1, 32768));
  Index source_capacity = source_capacity_value;
  loom::assume(loom::predicate::range(width_value, 1, 16));
  Index width = width_value;
  loom::assume(loom::predicate::range(row_bytes_value, 4, 20480) &&
               loom::predicate::multiple_of(row_bytes_value, 4));
  Offset row_bytes = row_bytes_value;
  Index first_span =
      static_cast<Index>(loom::kernel::workgroup::id.y);
  Index span_stride =
      static_cast<Index>(loom::kernel::workgroup::count.y);
  Index span_count = read_epoch_span_count(epoch);
  for (Index span = first_span; span < span_count;
       span = span + span_stride) {
    bool known = span_publishes(width, epoch, span);
    bool speculative = known == false;
    if (speculative) {
      Offset origin{12};
      Index packet_capacity = qwen38_packet_capacity;
      Index slot = span;
      loom::assume(loom::predicate::ge(slot, 0) &&
                   loom::predicate::lt(slot, packet_capacity));
      auto epoch_i32 = loom::buffer::cast<int>(epoch);
      auto descriptors = loom::buffer::view<loom::type::dynamic, 6>(
          epoch_i32, origin, loom::type::indices{packet_capacity});
      int count_word = loom::view::load(descriptors, slot, Index{0});
      int begin_word = loom::view::load(descriptors, slot, Index{2});
      Index count_value = loom::index::cast(count_word);
      loom::assume(loom::predicate::range(count_value, 1, width));
      Index count = count_value;
      Index begin = loom::index::cast(begin_word);
      CaptureShape shape = local_capture_shape();
      Index capacity = shape.capacity;
      bool compact = shape.compact;
      int selected_word = loom::view::load(descriptors, slot, Index{5});
      int first_word = compact ? selected_word : begin_word;
      Index first = loom::index::cast(first_word);
      Index c0{0};
      Index c1{1};
      Offset packet_bytes{4};
      Index threads{128};
      Index group = static_cast<Index>(loom::kernel::workgroup::id.x);
      Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
      Index packet = loom::index::madd(group, threads, thread);
      Offset byte = loom::index::scale(packet, packet_bytes);
      bool inside = byte < row_bytes;
      if (inside) {
        for (Index token = c0; token < count; token = token + c1) {
          Index source_value = begin + token;
          loom::assume(loom::predicate::range(source_value, 0, 32767) &&
                       loom::predicate::lt(source_value, source_capacity));
          Index source = source_value;
          Offset source_row = loom::index::scale(source, row_bytes);
          Offset source_origin = source_row + byte;
          Index position = first + token;
          Index destination = position;
          loom::assume(loom::predicate::ge(destination, 0) &&
                       loom::predicate::lt(destination, capacity));
          Offset destination_row =
              loom::index::scale(destination, row_bytes);
          Offset destination_base = capture_origin + destination_row;
          Offset destination_origin = destination_base + byte;
          if (token_ids) {
            Index mixed = runner_qwen38_mixed_inputs;
            int value =
                qwen38_input_token(mixed, source_capacity, input, source);
            auto capture_i32 = loom::buffer::cast<int>(capture);
            auto output_view =
                loom::buffer::view<1>(capture_i32, destination_origin, {});
            loom::view::store(value, output_view, c0);
          } else {
            auto input_i8 = loom::buffer::cast<signed char>(input);
            auto capture_i8 = loom::buffer::cast<signed char>(capture);
            auto input_view =
                loom::buffer::view<4>(input_i8, source_origin, {});
            auto output_view =
                loom::buffer::view<4>(capture_i8, destination_origin, {});
            Int8x4 value = loom::vector::load<Int8x4>(input_view, loom::type::indices{c0});
            loom::vector::store(value, output_view, loom::type::indices{c0});
          }
        }
      }
    }
  }
}

static loom::kernel::configuration configure_capture_rows(
    bool neural_enabled, Index span_capacity, Offset row_bytes) {
  loom::assume(loom::predicate::range(span_capacity, 1, 2147483647));
  Index capacity = span_capacity;
  Index spans = loom::index::min(capacity, Index{16});
  Index bytes = loom::index::cast(row_bytes);
  Index rounding{511};
  Index group_bytes{512};
  Index rounded = bytes + rounding;
  Index groups = rounded / group_bytes;
  Index threads{128};
  Index c1{1};
  Index c0_index{0};
  Index active_groups = neural_enabled ? groups : c0_index;
  return {{loom::index::cast<unsigned>(active_groups),
           loom::index::cast<unsigned>(spans), 1u},
          {128u, 1u, 1u}};
}

[[loom::kernel(configure_capture_rows),
  loom::symbol("flash_next_capture_rows")]]
void flash_next_capture_rows(Index source_capacity_value, Index width_value,
                             Offset row_bytes_value, Bytes epoch, Bytes input,
                             Bytes capture, Offset capture_origin) {
  bool token_ids = false;
  capture_rows_apply(token_ids, source_capacity_value, width_value,
                     row_bytes_value, epoch, input, capture, capture_origin);
}

// ID replay retains a compact I32 plane even when the immutable source uses
// media records. Reuse the exact speculative-span selection of vector capture.
static loom::kernel::configuration configure_capture_ids() {
  Index capacity = flash_next_span_capacity;
  Index spans = loom::index::min(capacity, Index{16});
  Index c1{1};
  return {{1u, loom::index::cast<unsigned>(spans), 1u}, {128u, 1u, 1u}};
}

[[loom::kernel(configure_capture_ids),
  loom::symbol("flash_next_capture_ids")]]
void flash_next_capture_ids(Bytes epoch, Bytes input, Bytes capture,
                            Offset capture_origin) {
  bool token_ids = true;
  Index capacity = flash_next_token_count;
  Index width = flash_next_verification_width;
  Offset row_bytes{4};
  capture_rows_apply(token_ids, capacity, width, row_bytes, epoch, input,
                     capture, capture_origin);
}

// The PLE convolution retains nine chronological normalized input rows. Commit
// them after acceptance without recomputing the PLE table, gate, or convolution.
// Ascending publication reads strictly later old-history slots, so reader and
// writer may be the same retained slot without a scratch history.
static loom::kernel::configuration configure_commit_ple_history() {
  // Qwen3-Coder-Next hidden size 2048 divided by the 128-channel tile.
  Index groups{16};
  Index span_capacity = flash_next_span_capacity;
  Index spans = loom::index::min(span_capacity, Index{16});
  Index c1{1};
  return {{loom::index::cast<unsigned>(groups),
           loom::index::cast<unsigned>(spans), 1u},
          {128u, 1u, 1u}};
}

[[loom::kernel(configure_commit_ple_history),
  loom::symbol("flash_next_commit_ple_history")]]
void flash_next_commit_ple_history(Offset history_origin, Bytes epoch,
                                   Bytes rows, Bytes input, Bytes arena) {
  Index capacity = flash_next_token_count;
  Index first_span =
      static_cast<Index>(loom::kernel::workgroup::id.y);
  Index span_stride =
      static_cast<Index>(loom::kernel::workgroup::count.y);
  Index span_count = read_epoch_span_count(epoch);
  for (Index span = first_span; span < span_count;
       span = span + span_stride) {
    SpanState state = load_span_state(epoch, rows, span, history_origin,
                                      capacity);
    Index begin = state.begin;
    Index end = state.end;
    bool fresh = state.fresh;
    Offset reader = state.reader;
    Offset writer = state.writer;
    Index c0{0};
    Index c1{1};
    Index c4{4};
    Index c9{9};
    Index threads{128};
    Index group = static_cast<Index>(loom::kernel::workgroup::id.x);
    Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
    Index packet = loom::index::madd(group, threads, thread);
    Index channel = packet * c4;
    Offset origin{0};
    QwenDimensions dims = qwen_dimensions();
    Index hidden = dims.hidden;
    Index width = hidden * c4;
    auto input_bf16 = loom::buffer::cast<std::bfloat16_t>(input);
    auto arena_bf16 = loom::buffer::cast<std::bfloat16_t>(arena);
    auto source = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
        input_bf16, origin, loom::type::indices{capacity, width});
    auto previous = loom::buffer::view<9, loom::type::dynamic>(
        arena_bf16, reader, loom::type::indices{width});
    auto output = loom::buffer::view<9, loom::type::dynamic>(
        arena_bf16, writer, loom::type::indices{width});
    Index count = end - begin;
    BFloat4 empty = BFloat4{0.0f, 0.0f, 0.0f, 0.0f};
    // The oldest retained row always comes from a later old-history slot.
    // Ascending publication cannot overwrite a subsequent source row.
    for (Index slot = c0; slot < c9; slot = slot + c1) {
      Index relative = slot + count;
      bool old = loom::index::ult(relative, c9);
      BFloat4 value = empty;
      if (old) {
        if (fresh) {
          value = empty;
        } else {
          Index old_slot = relative;
          loom::assume(loom::predicate::range(old_slot, 0, 8));
          value = loom::vector::load<BFloat4>(
              previous, loom::type::indices{old_slot, channel});
        }
      } else {
        Index tail = relative - c9;
        Index token_value = begin + tail;
        loom::assume(loom::predicate::range(token_value, 0, 32767) &&
                     loom::predicate::lt(token_value, capacity));
        Index token = token_value;
        value = loom::vector::load<BFloat4>(
            source, loom::type::indices{token, channel});
      }
      loom::vector::store(value, output,
                          loom::type::indices{slot, channel});
    }
  }
}

// The activation plane remains packed in original packet order. Ordinary
// inference binds no capture storage and has no capture dispatches.
[[loom::command_program,
  loom::symbol("flash_next_capture_inputs")]]
void flash_next_capture_inputs(bool neural_enabled, Offset prefix_bytes,
                               Offset row_bytes, [[loom::launch]] Bytes epoch,
                               Bytes input, Bytes capture) {
  Index width = flash_next_verification_width;
  Index c0{0};
  bool enabled = loom::index::ugt(width, c0);
  if (enabled) {
    Index tokens = flash_next_token_count;
    Index spans = flash_next_span_capacity;
    CaptureShape shape = local_capture_shape();
    Index capacity = shape.capacity;
    Offset origin = loom::index::scale(capacity, prefix_bytes);
    loom::kernel::launch<flash_next_capture_rows>(
        loom::kernel::workload(neural_enabled, spans, row_bytes), tokens,
        width, row_bytes, epoch, input, capture, origin);
  }
}
