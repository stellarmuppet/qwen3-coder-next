// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Text service control storage: bootstrap allocations, private arena views,
// control recipe creation/growth, and fixed-size helper geometry.

#include "../service.h"

struct ControlContextResult {
  long long packet_capacity;
  Offset provider_origin;
};

struct ControlResizeResult {
  Bytes state;
  long long packet_capacity;
  long long feedback_capacity;
  long long context;
  long long pool;
  long long pins;
  bool packed;
  bool enabled;
  bool dflash;
};

[[loom::symbol("qwen38.allocation")]]
void qwen38_allocation(Bytes records, Index slot, long long bytes,
                       long long initial_zero_bytes) {
  auto bounded_slot = slot;
  loom::assume(loom::predicate::range(bounded_slot, 0, 10));
  auto records_i64 = loom::buffer::cast<long long>(records);
  auto view = loom::buffer::view<11, 3>(records_i64, {});
  loom::view::store(bytes, view, bounded_slot, Index{0});
  loom::view::store(256LL, view, bounded_slot, Index{1});
  loom::view::store(initial_zero_bytes, view, bounded_slot, Index{2});
}

[[loom::symbol("qwen38.row_view")]]
void qwen38_row_view(Bytes records, Index row_count, Index row, Index slot,
                     long long offset, long long length) {
  auto bounded_row = row;
  loom::assume(loom::predicate::range(bounded_row, 0, 2147483647));
  loom::assume(loom::predicate::lt(bounded_row, row_count));
  auto bounded_slot = slot;
  loom::assume(loom::predicate::range(bounded_slot, 0, 3));
  auto records_i64 = loom::buffer::cast<long long>(records);
  auto view = loom::buffer::view<loom::type::dynamic, 4, 2>(
      records_i64, loom::type::indices{row_count});
  loom::view::store(offset, view, bounded_row, bounded_slot, Index{0});
  loom::view::store(length, view, bounded_row, bounded_slot, Index{1});
}

[[loom::symbol("qwen38.padded_tokens")]]
long long qwen38_padded_tokens(long long tokens) {
  unsigned long long value = static_cast<unsigned long long>(tokens);
  return static_cast<long long>((value + 1ULL) / 2ULL * 2ULL);
}

[[loom::symbol("qwen38.proposal_level")]]
int qwen38_proposal_level(int count) {
  int previous = count - 1;
  int leading = loom::scalar::ctlzi(previous);
  return 32 - leading;
}

[[loom::symbol("qwen38.transfer_bytes")]]
Offset qwen38_transfer_bytes() { return Offset{520}; }

Offset control_trailer_bytes() {
  return Offset{72} + qwen38_transfer_bytes();
}

[[loom::symbol("qwen38.speculation_origin")]]
Offset qwen38_speculation_origin(Bytes state) {
  Offset bytes = loom::buffer::length(state);
  return bytes - (Offset{48} + control_trailer_bytes());
}

Offset control_provider_origin(long long rows_arg) {
  long long rows = rows_arg;
  loom::assume(loom::predicate::range(rows, 1, 2147483647));
  Index count = loom::index::cast(rows);
  Offset policy_bytes = loom::index::scale(count, Offset{24});
  return Offset{40} + policy_bytes;
}

[[loom::symbol("qwen38.control_create")]]
Bytes qwen38_control_create(
    long long packet_capacity, long long feedback_capacity, long long context,
    long long pool, long long rows, long long pins, bool packed, bool enabled,
    bool dflash, Offset provider_bytes) {
  Offset provider_origin = control_provider_origin(rows);
  Offset catalog_origin = provider_origin + provider_bytes;
  Offset recipe_origin = catalog_origin + Offset{48};
  Offset state_bytes = recipe_origin + control_trailer_bytes();
  auto* state_ptr = loom::buffer::alloca<loom::memory_space::private_, 8>(
      state_bytes);
  Bytes state = loom::buffer::root(state_ptr);
  loom::buffer::fill(0, state, Offset{0}, state_bytes);
  auto state_i64 = loom::buffer::cast<long long>(state);
  auto recipe =
      loom::buffer::view<9>(state_i64, recipe_origin, {});
  long long packed_word = packed ? 1 : 0;
  long long enabled_word = enabled ? 1 : 0;
  long long dflash_word = dflash ? 1 : 0;
  loom::view::store(packet_capacity, recipe, Index{0});
  loom::view::store(context, recipe, Index{1});
  loom::view::store(pool, recipe, Index{2});
  loom::view::store(rows, recipe, Index{3});
  loom::view::store(pins, recipe, Index{4});
  loom::view::store(packed_word, recipe, Index{5});
  loom::view::store(enabled_word, recipe, Index{6});
  loom::view::store(dflash_word, recipe, Index{7});
  loom::view::store(feedback_capacity, recipe, Index{8});
  return state;
}

Offset control_recipe_origin(Bytes state) {
  return loom::buffer::length(state) - control_trailer_bytes();
}

[[loom::symbol("qwen38.control_has_draft")]]
bool qwen38_control_has_draft(Bytes state) {
  Offset origin = control_recipe_origin(state);
  auto state_i64 = loom::buffer::cast<long long>(state);
  auto recipe = loom::buffer::view<9>(state_i64, origin, {});
  long long word = loom::view::load(recipe, Index{6});
  return word != 0;
}

[[loom::symbol("qwen38.control_context")]]
ControlContextResult qwen38_control_context(Bytes state) {
  Offset recipe_origin = control_recipe_origin(state);
  auto state_i64 = loom::buffer::cast<long long>(state);
  auto recipe = loom::buffer::view<9>(state_i64, recipe_origin, {});
  long long packet_capacity = loom::view::load(recipe, Index{0});
  long long rows = loom::view::load(recipe, Index{3});
  return {packet_capacity, control_provider_origin(rows)};
}

[[loom::symbol("qwen38.control_resize")]]
ControlResizeResult qwen38_control_resize(Bytes state, long long rows) {
  Offset recipe_origin = control_recipe_origin(state);
  auto state_i64 = loom::buffer::cast<long long>(state);
  auto recipe = loom::buffer::view<9>(state_i64, recipe_origin, {});
  long long packet_capacity = loom::view::load(recipe, Index{0});
  long long context = loom::view::load(recipe, Index{1});
  long long pool = loom::view::load(recipe, Index{2});
  long long pins = loom::view::load(recipe, Index{4});
  long long packed_word = loom::view::load(recipe, Index{5});
  long long enabled_word = loom::view::load(recipe, Index{6});
  long long dflash_word = loom::view::load(recipe, Index{7});
  long long feedback_capacity = loom::view::load(recipe, Index{8});
  bool packed = packed_word != 0;
  bool enabled = enabled_word != 0;
  bool dflash = dflash_word != 0;
  ControlContextResult old_context = qwen38_control_context(state);
  Offset catalog_origin = qwen38_speculation_origin(state);
  Offset provider_bytes = catalog_origin - old_context.provider_origin;
  Bytes grown = qwen38_control_create(
      packet_capacity, feedback_capacity, context, pool, rows, pins, packed,
      enabled, dflash, provider_bytes);
  ControlContextResult new_context = qwen38_control_context(grown);
  Offset retained_bytes = recipe_origin - old_context.provider_origin;
  loom::buffer::copy(state, Offset{0}, grown, Offset{0},
                     old_context.provider_origin);
  loom::buffer::copy(state, old_context.provider_origin, grown,
                     new_context.provider_origin, retained_bytes);
  return {grown, packet_capacity, feedback_capacity, context, pool, pins,
          packed, enabled, dflash};
}
