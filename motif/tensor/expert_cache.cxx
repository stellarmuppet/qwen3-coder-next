// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Routed-expert cache planning, directory publication, and bank fill kernels.

#include "../motif.h"

using Index = loom::type::index;
using Offset = loom::type::offset;
using Bytes = loom::type::buffer<unsigned char>;
using IntView =
    loom::type::view<loom::type::shape<loom::type::dynamic>, int>;
using Int4 = int __attribute__((ext_vector_type(4)));

// Replace the demand histogram in place with the physical slot of each
// demanded key.
static LOOM_INLINE void expert_cache_plan(Index keys, Index layer, Index layers,
                                          Index retained_arg, Bytes state,
                                          IntView counts) {
  Index rank = static_cast<Index>(loom::kernel::workitem::id.x);
  int rank_word = loom::index::cast<int>(rank);
  Offset c0_offset{0};
  Offset records_origin{8};
  Offset word_bytes{4};
  Offset size = loom::index::scale(keys, word_bytes);
  Offset fills_origin = records_origin + size;
  auto state_i32 = loom::buffer::cast<int>(state);
  auto header = loom::buffer::view<2>(state_i32, c0_offset, {});
  auto entries = loom::buffer::view<loom::type::dynamic>(
      state_i32, records_origin, loom::type::indices{keys});
  auto fills = loom::buffer::view<loom::type::dynamic>(
      state_i32, fills_origin, loom::type::indices{keys});
  loom::assume(loom::predicate::range(retained_arg, 0, keys));
  Index retained = retained_arg;
  int capacity = loom::index::cast<int>(retained);

  int c0 = 0;
  int c1 = 1;
  unsigned int shift = 10u;
  unsigned int mask = 1023u;
  unsigned int tag = 1048576u;
  unsigned int high = 20u;
  bool ready = loom::view::load(header, Index{0}) != c0;
  int key = rank_word;
  int prior = rank_word;
  bool valid = false;
  if (ready) {
    int entry = loom::view::load(entries, rank);
    unsigned int entry_u = static_cast<unsigned int>(entry);
    unsigned int mapped = entry_u & mask;
    unsigned int upper = entry_u >> shift;
    unsigned int slot = upper & mask;
    bool present = entry_u >= tag;
    key = static_cast<int>(mapped);
    prior = static_cast<int>(slot);
    valid = present;
  }
  Index entry_index = loom::index::cast(key);
  loom::assume(loom::predicate::ge(entry_index, 0) &&
               loom::predicate::lt(entry_index, keys));
  Index id = entry_index;
  int uses = loom::view::load(counts, id);
  bool active = uses != c0;
  unsigned int rank_u = static_cast<unsigned int>(rank_word);
  unsigned int capacity_u = static_cast<unsigned int>(capacity);
  bool inside = rank_u < capacity_u;
  unsigned int within = inside ? 1u : 0u;
  unsigned int miss_bit = valid ? 0u : tag;
  unsigned int inside_bit = within << shift;
  unsigned int bits = miss_bit | inside_bit;
  unsigned int bits1 = bits | 1u;
  unsigned int delta = active ? bits1 : 0u;
  // Scan three counts in one word, from low bits to high: demand, demand
  // already inside the prefix, and misses.
  unsigned int prefix = loom::kernel::workgroup::scan::addi<
      loom::kernel::scan_mode::exclusive>(delta);
  unsigned int summary = loom::kernel::workgroup::reduce::addi(delta);
  unsigned int wanted = summary & mask;
  unsigned int tmp = summary >> shift;
  unsigned int pinned = tmp & mask;
  unsigned int miss_count = summary >> high;
  unsigned int before = prefix & mask;
  unsigned int unused = rank_u - before;
  unsigned int deferred = wanted + unused;
  unsigned int ordered = active ? before : deferred;
  Index index_value = loom::index::cast(ordered);
  loom::assume(loom::predicate::ge(index_value, 0) &&
               loom::predicate::lt(index_value, keys));
  Index next = index_value;
  bool outside = ordered >= capacity_u;
  bool evicted = inside && outside;
  auto* released_storage =
      loom::buffer::alloca<loom::memory_space::workgroup, 16>(size);
  Bytes released_bytes = loom::buffer::root(released_storage);
  auto released_i32 = loom::buffer::cast<int>(released_bytes);
  auto released = loom::buffer::view<loom::type::dynamic>(
      released_i32, c0_offset, loom::type::indices{keys});
  if (evicted) {
    unsigned int start = wanted > capacity_u ? wanted : capacity_u;
    unsigned int ordinal = ordered - start;
    unsigned int arriving = pinned + ordinal;
    Index arriving_index = loom::index::cast(arriving);
    loom::assume(loom::predicate::ge(arriving_index, 0) &&
                 loom::predicate::lt(arriving_index, keys));
    Index owner = arriving_index;
    loom::view::store(prior, released, owner);
  }
  loom::kernel::barrier<loom::memory_space::workgroup,
                        loom::atomic::scope::workgroup,
                        loom::atomic::ordering::acq_rel>();
  // All old entries and the ready word must be read before writing the
  // permuted directory, possibly from different invocations.
  loom::kernel::barrier<loom::memory_space::global,
                        loom::atomic::scope::workgroup,
                        loom::atomic::ordering::acq_rel>();
  bool unchanged = inside || outside;
  int selected = 0;
  if (unchanged) {
    selected = outside ? static_cast<int>(ordered) : prior;
  } else {
    selected = loom::view::load(released, next);
  }
  unsigned int selected_u = static_cast<unsigned int>(selected);
  unsigned int key_u = static_cast<unsigned int>(key);
  unsigned int value = selected_u << shift;
  unsigned int pair = value | key_u;
  Index c1_index{1};
  Index last_layer = layers - c1_index;
  Index bank = outside ? last_layer : layer;
  Index base = bank * retained;
  int bias = loom::index::cast<int>(base);
  unsigned int physical =
      static_cast<unsigned int>(bias) + selected_u;
  bool write = delta >= tag;
  if (write) {
    unsigned int fill_word = prefix >> high;
    Index fill_index = loom::index::cast(fill_word);
    loom::assume(loom::predicate::ge(fill_index, 0) &&
                 loom::predicate::lt(fill_index, keys));
    Index fill = fill_index;
    unsigned int slot_bits = physical << shift;
    unsigned int request = slot_bits | key_u;
    loom::view::store(static_cast<int>(request), fills, fill);
  }
  bool retaining = valid || active;
  int flag = retaining ? static_cast<int>(tag) : c0;
  int installed = outside ? c0 : flag;
  unsigned int record = pair | static_cast<unsigned int>(installed);
  loom::view::store(static_cast<int>(record), entries, next);
  loom::view::store(static_cast<int>(physical), counts, id);
  bool leader = rank_word == c0;
  if (leader) {
    bool complete = miss_count == 0u;
    int committed = complete ? c1 : c0;
    loom::view::store(committed, header, Index{0});
    loom::view::store(static_cast<int>(miss_count), header, Index{1});
  }
  loom::kernel::barrier<loom::memory_space::workgroup,
                        loom::atomic::scope::workgroup,
                        loom::atomic::ordering::acq_rel>();
}

// With grouping, publish records and preserve logical IDs. Without grouping,
// translate IDs in place and leave ranks/tasks untouched.
[[loom::inline]]
void expert_cache_routes(Index capacity, Index tokens, Index routes_per_token,
                         Index keys, Index record_rows, Index layer,
                         Index layers, Index retained, Bytes state, Bytes ids,
                         bool grouped, Bytes ranks, Bytes tasks) {
  Offset origin{0};
  Offset word{4};
  Offset size = loom::index::scale(keys, word);
  auto* scratch_storage =
      loom::buffer::alloca<loom::memory_space::workgroup, 16>(size);
  Bytes scratch = loom::buffer::root(scratch_storage);
  auto scratch_i32 = loom::buffer::cast<int>(scratch);
  auto counts = loom::buffer::view<loom::type::dynamic>(
      scratch_i32, origin, loom::type::indices{keys});
  expert_routes_count(capacity, tokens, routes_per_token, keys, ids, grouped,
                      ranks, counts);
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  int population = loom::view::load(counts, thread);
  expert_cache_plan(keys, layer, layers, retained, state, counts);
  if (grouped) {
    int physical = loom::view::load(counts, thread);
    expert_routes_publish(capacity, tokens, routes_per_token, keys,
                          record_rows, ids, ranks, tasks, population, physical);
  } else {
    Index total = capacity * routes_per_token;
    Index live = tokens * routes_per_token;
    auto ids_i32 = loom::buffer::cast<int>(ids);
    auto selections = loom::buffer::view<loom::type::dynamic>(
        ids_i32, origin, loom::type::indices{total});
    for (Index route = thread; route < live; route = route + keys) {
      int word_id = loom::view::load(selections, route);
      Index value = loom::index::cast(word_id);
      loom::assume(loom::predicate::ge(value, 0) &&
                   loom::predicate::lt(value, keys));
      Index key = value;
      int slot = loom::view::load(counts, key);
      loom::view::store(slot, selections, route);
    }
  }
}

// Only one invocation in the consumer publishes the completed refill.
[[loom::inline]]
void expert_cache_commit(Bytes state) {
  Index tx = static_cast<Index>(loom::kernel::workitem::id.x);
  Index ty = static_cast<Index>(loom::kernel::workitem::id.y);
  Index tz = static_cast<Index>(loom::kernel::workitem::id.z);
  Index txy = tx + ty;
  Index thread = txy + tz;
  Index gx = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index gy = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index gz = static_cast<Index>(loom::kernel::workgroup::id.z);
  Index xy = gx + gy;
  Index group = xy + gz;
  Index c0{0};
  bool first_group = group == c0;
  bool first_thread = thread == c0;
  bool leader = first_thread && first_group;
  if (leader) {
    Offset origin{0};
    auto state_i32 = loom::buffer::cast<int>(state);
    auto ready = loom::buffer::view<1>(state_i32, origin, {});
    int c1 = 1;
    loom::view::store(c1, ready, Index{0});
  }
}

static LOOM_INLINE void copy_expert_span(Bytes source, Bytes destination,
                                         Offset from, Offset to, Index words) {
  auto in = loom::buffer::assume::alignment<16>(source);
  auto out = loom::buffer::assume::alignment<16>(destination);
  auto input_i32 = loom::buffer::cast<int>(in);
  auto output_i32 = loom::buffer::cast<int>(out);
  auto input = loom::buffer::view<loom::type::dynamic>(
      input_i32, from, loom::type::indices{words});
  auto output = loom::buffer::view<loom::type::dynamic>(
      output_i32, to, loom::type::indices{words});
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  Index c4{4};
  Index start = thread * c4;
  Index step{1024};
  Index c0{0};
  Index c1{1};
  Index blocks = words / step;
  [[loom::unroll, loom::schedule("linear")]]
  for (Index b = Index{0}; b < blocks; b = b + Index{1}) {
    Index i = loom::index::madd(b, step, start);
    Int4 v = loom::vector::load<Int4>(input, loom::type::indices{i});
    loom::vector::store(v, output, loom::type::indices{i});
  }
  Index tail = words % step;
  bool is_tail = loom::index::ult(start, tail);
  if (is_tail) {
    Index i = loom::index::madd(blocks, step, start);
    Int4 v = loom::vector::load<Int4>(input, loom::type::indices{i});
    loom::vector::store(v, output, loom::type::indices{i});
  }
}

// The longest projection determines the number of jobs.
static LOOM_INLINE void copy_expert_tile(Bytes source, Bytes destination,
                                         Index key, Index slot, Index tile,
                                         Offset bytes) {
  Index span = loom::index::cast(bytes);
  Index width{16384};
  Offset tile_bytes{16384};
  Index tiles = span / width;
  Index tail = span % width;
  Offset a = loom::index::scale(key, bytes);
  Offset b = loom::index::scale(slot, bytes);
  Offset c = loom::index::scale(tile, tile_bytes);
  Offset from = a + c;
  Offset to = b + c;
  bool is_full = loom::index::ult(tile, tiles);
  if (is_full) {
    Index words{4096};
    copy_expert_span(source, destination, from, to, words);
  } else {
    bool last = tile == tiles;
    if (last) {
      Index c4{4};
      Index words = tail / c4;
      copy_expert_span(source, destination, from, to, words);
    }
  }
}

// Stride over missing tiles from one list of (logical key, physical slot)
// pairs. An all-hit cohort never touches any of the source banks.
[[loom::inline]]
void expert_cache_fill(Index keys, Index slots, Offset gate_bytes,
                       Offset up_bytes, Offset down_bytes, Bytes state,
                       Bytes src_g, Bytes src_u, Bytes src_d, Bytes dst_g,
                       Bytes dst_u, Bytes dst_d) {
  expert_cache_fill_split(keys, slots, gate_bytes, up_bytes, down_bytes, state,
                          src_g, src_u, src_d, dst_g, dst_u, dst_d, slots,
                          dst_g, dst_u, dst_d);
}

// Resolve the destination before copying the tile. Only the prefix survives a
// change of cohort when the caller binds temporary spill banks.
[[loom::inline]]
void expert_cache_fill_split(Index keys, Index slots, Offset gate_bytes,
                             Offset up_bytes, Offset down_bytes, Bytes state,
                             Bytes src_g, Bytes src_u, Bytes src_d, Bytes dst_g,
                             Bytes dst_u, Bytes dst_d, Index split,
                             Bytes spill_g, Bytes spill_u, Bytes spill_d) {
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Offset origin{0};
  auto state_i32 = loom::buffer::cast<int>(state);
  auto header = loom::buffer::view<2>(state_i32, origin, {});
  int loaded = loom::view::load(header, Index{1});
  Index value = loom::index::cast(loaded);
  loom::assume(loom::predicate::range(value, 0, keys));
  Index misses = value;
  Offset record_origin{8};
  Offset word_bytes{4};
  Offset size = loom::index::scale(keys, word_bytes);
  Offset fills_origin = record_origin + size;
  auto entries = loom::buffer::view<loom::type::dynamic>(
      state_i32, fills_origin, loom::type::indices{keys});
  Index g = loom::index::cast(gate_bytes);
  Index u = loom::index::cast(up_bytes);
  Index d = loom::index::cast(down_bytes);
  Index gate_up = loom::index::max(g, u);
  Index span = loom::index::max(gate_up, d);
  Index bias{16383};
  Index width{16384};
  Index rounded = span + bias;
  Index stride = rounded / width;
  Index work = misses * stride;
  for (Index job = worker; job < work; job = job + workers) {
    Index row = job / stride;
    Index tile = job % stride;
    unsigned int mask = 1023u;
    unsigned int shift = 10u;
    int pair = loom::view::load(entries, row);
    unsigned int pair_u = static_cast<unsigned int>(pair);
    unsigned int low = pair_u & mask;
    unsigned int upper = pair_u >> shift;
    Index key0 = loom::index::cast(static_cast<int>(low));
    Index slot0 = loom::index::cast(static_cast<int>(upper));
    loom::assume(loom::predicate::ge(key0, 0) &&
                 loom::predicate::lt(key0, keys));
    loom::assume(loom::predicate::ge(slot0, 0) &&
                 loom::predicate::lt(slot0, slots));
    Index key = key0;
    Index physical = slot0;
    ExpertBankSlotResult bank = expert_bank_slot(physical, slots, split);
    Index slot = bank.local;
    bool temporary = bank.temporary;
    Bytes gate_bank = temporary ? spill_g : dst_g;
    Bytes up_bank = temporary ? spill_u : dst_u;
    Bytes down_bank = temporary ? spill_d : dst_d;
    copy_expert_tile(src_g, gate_bank, key, slot, tile, gate_bytes);
    copy_expert_tile(src_u, up_bank, key, slot, tile, up_bytes);
    copy_expert_tile(src_d, down_bank, key, slot, tile, down_bytes);
  }
}
