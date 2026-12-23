// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Expert route grouping, ranking, and task-table publication.

#include "../motif.h"

using Index = loom::type::index;
using Offset = loom::type::offset;
using Bytes = loom::type::buffer<unsigned char>;
using IntView =
    loom::type::view<loom::type::shape<loom::type::dynamic>, int>;

// Fill and both projections use the same ordinal.
[[loom::pure, loom::inline]]
ExpertBankSlotResult expert_bank_slot(Index physical, Index slots,
                                      Index split) {
  bool separate = loom::index::ult(split, slots);
  bool suffix = loom::index::uge(physical, split);
  bool temporary = separate && suffix;
  Index c0{0};
  Index base = temporary ? split : c0;
  Index local = physical - base;
  return {local, temporary};
}

// A table has at most one record per route and at most one partial record
// per expert in addition to floor(routes/rows) complete records.
[[loom::pure, loom::inline]]
ExpertRoutesExtent expert_routes_extent(Index capacity,
                                        Index routes_per_token, Index experts,
                                        Index record_rows) {
  Index header_fields{2};
  Offset word_bytes{4};
  Index routes = capacity * routes_per_token;
  Index full_records = routes / record_rows;
  Index population_bound = full_records + experts;
  bool route_bound_is_smaller =
      loom::index::ult(routes, population_bound);
  Index records = route_bound_is_smaller ? routes : population_bound;
  Index fields = record_rows + header_fields;
  Offset record_bytes = loom::index::scale(fields, word_bytes);
  Offset table_bytes = loom::index::scale(records, record_bytes);
  Offset bytes = table_bytes + word_bytes;
  return {records, fields, bytes};
}

// One lane per logical expert.
[[loom::inline]]
void expert_routes_count(Index capacity, Index tokens, Index routes_per_token,
                         Index expert_count, Bytes ids, bool grouped,
                         Bytes ranks, IntView counters) {
  Index c1{1};
  Index last_expert = expert_count - c1;
  Offset origin{0};
  int c0_word = 0;
  int c1_word = 1;
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  Index route_capacity = capacity * routes_per_token;
  Index routes = tokens * routes_per_token;
  auto ids_i32 = loom::buffer::cast<int>(ids);
  auto ranks_i32 = loom::buffer::cast<int>(ranks);
  auto selections = loom::buffer::view<loom::type::dynamic>(
      ids_i32, origin, loom::type::indices{route_capacity});
  auto rank_view = loom::buffer::view<loom::type::dynamic>(
      ranks_i32, origin, loom::type::indices{route_capacity});
  loom::view::store(c0_word, counters, thread);
  loom::kernel::barrier<loom::memory_space::workgroup,
                        loom::atomic::scope::workgroup,
                        loom::atomic::ordering::acq_rel>();
  for (Index route = thread; route < routes; route = route + expert_count) {
    int expert_word = loom::view::load(selections, route);
    Index expert_value = loom::index::cast(expert_word);
    loom::assume(loom::predicate::range(expert_value, 0, last_expert));
    Index expert = expert_value;
    int rank = loom::view::atomic::rmw<
        loom::atomic::kind::addi, loom::atomic::ordering::relaxed,
        loom::atomic::scope::workgroup>(c1_word, counters, expert);
    if (grouped) {
      loom::view::store(rank, rank_view, route);
    }
  }
  loom::kernel::barrier<loom::memory_space::workgroup,
                        loom::atomic::scope::workgroup,
                        loom::atomic::ordering::acq_rel>();
}

// The table is ordered by logical expert. Only its weight-bank ordinal varies
// with placement.
[[loom::inline]]
void expert_routes_publish(Index capacity, Index tokens,
                           Index routes_per_token, Index expert_count,
                           Index record_rows, Bytes ids, Bytes ranks,
                           Bytes tasks, int population_word, int expert_word) {
  Index c0{0};
  Index c1{1};
  Index c2{2};
  ExpertRoutesExtent extent =
      expert_routes_extent(capacity, routes_per_token, expert_count,
                           record_rows);
  Index record_capacity = extent.records;
  Index record_fields = extent.fields;
  Offset record_bytes = extent.bytes;
  (void)record_bytes;
  Index last_expert = expert_count - c1;
  Offset origin{0};
  Offset record_origin{4};
  Offset local_bytes = loom::index::scale(expert_count, record_origin);
  int c0_word = 0;
  Index padding = record_rows - c1;
  int padding_word = loom::index::cast<int>(padding);
  int rows_word = loom::index::cast<int>(record_rows);
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  Index route_capacity = capacity * routes_per_token;
  Index last_route = route_capacity - c1;
  Index routes = tokens * routes_per_token;
  auto ids_i32 = loom::buffer::cast<int>(ids);
  auto ranks_i32 = loom::buffer::cast<int>(ranks);
  auto tasks_i32 = loom::buffer::cast<int>(tasks);
  auto selections = loom::buffer::view<loom::type::dynamic>(
      ids_i32, origin, loom::type::indices{route_capacity});
  auto rank_view = loom::buffer::view<loom::type::dynamic>(
      ranks_i32, origin, loom::type::indices{route_capacity});
  auto records = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      tasks_i32, record_origin,
      loom::type::indices{record_capacity, record_fields});
  auto header = loom::buffer::view<1>(tasks_i32, origin, {});
  auto* offsets_storage =
      loom::buffer::alloca<loom::memory_space::workgroup, 16>(local_bytes);
  Bytes offsets_bytes = loom::buffer::root(offsets_storage);
  auto offsets_i32 = loom::buffer::cast<int>(offsets_bytes);
  auto offsets = loom::buffer::view<loom::type::dynamic>(
      offsets_i32, origin, loom::type::indices{expert_count});
  int rounded = population_word + padding_word;
  int tile_word = rounded / rows_word;
  int first_word = loom::kernel::workgroup::scan::addi<
      loom::kernel::scan_mode::exclusive>(tile_word);
  loom::view::store(first_word, offsets, thread);
  bool last = thread == last_expert;
  if (last) {
    int total = first_word + tile_word;
    loom::view::store(total, header, Index{0});
  }
  Index tiles = loom::index::cast(tile_word);
  Index first = loom::index::cast(first_word);
  Index population = loom::index::cast(population_word);
  for (Index tile = c0; tile < tiles; tile = tile + c1) {
    Index task_value = first + tile;
    loom::assume(loom::predicate::ge(task_value, 0) &&
                 loom::predicate::lt(task_value, record_capacity));
    Index task = task_value;
    Index consumed = tile * record_rows;
    Index remaining = population - consumed;
    bool partial = loom::index::ult(remaining, record_rows);
    Index live_value = partial ? remaining : record_rows;
    loom::assume(loom::predicate::range(live_value, 1, record_rows));
    Index live = live_value;
    int live_word = loom::index::cast<int>(live);
    loom::view::store(expert_word, records, task, Index{0});
    loom::view::store(live_word, records, task, Index{1});
    for (Index ordinal = live; ordinal < record_rows; ordinal = ordinal + c1) {
      Index field = ordinal + c2;
      loom::view::store(c0_word, records, task, field);
    }
  }
  loom::kernel::barrier<loom::memory_space::workgroup,
                        loom::atomic::scope::workgroup,
                        loom::atomic::ordering::acq_rel>();
  for (Index route = thread; route < routes; route = route + expert_count) {
    int expert_word = loom::view::load(selections, route);
    Index expert_value = loom::index::cast(expert_word);
    loom::assume(loom::predicate::range(expert_value, 0, last_expert));
    Index expert = expert_value;
    int rank_word = loom::view::load(rank_view, route);
    Index rank_value = loom::index::cast(rank_word);
    loom::assume(loom::predicate::range(rank_value, 0, last_route));
    Index rank = rank_value;
    int first_word = loom::view::load(offsets, expert);
    Index first = loom::index::cast(first_word);
    Index tile = rank / record_rows;
    Index ordinal_value = rank % record_rows;
    loom::assume(loom::predicate::ge(ordinal_value, 0) &&
                 loom::predicate::lt(ordinal_value, record_rows));
    Index ordinal = ordinal_value;
    Index field = ordinal + c2;
    Index task_value = first + tile;
    loom::assume(loom::predicate::ge(task_value, 0) &&
                 loom::predicate::lt(task_value, record_capacity));
    Index task = task_value;
    int route_word = loom::index::cast<int>(route);
    loom::view::store(route_word, records, task, field);
  }
}

[[loom::inline]]
void expert_routes_group(Index capacity, Index tokens, Index routes_per_token,
                         Index expert_count, Index record_rows, Bytes ids,
                         Bytes ranks, Bytes tasks) {
  Offset origin{0};
  Offset record_origin{4};
  Offset local_bytes = loom::index::scale(expert_count, record_origin);
  auto* counter_storage =
      loom::buffer::alloca<loom::memory_space::workgroup, 16>(local_bytes);
  Bytes counter_bytes = loom::buffer::root(counter_storage);
  auto counter_i32 = loom::buffer::cast<int>(counter_bytes);
  auto counters = loom::buffer::view<loom::type::dynamic>(
      counter_i32, origin, loom::type::indices{expert_count});
  bool grouped = true;
  expert_routes_count(capacity, tokens, routes_per_token, expert_count, ids,
                      grouped, ranks, counters);
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  int population = loom::view::load(counters, thread);
  int expert = loom::index::cast<int>(thread);
  expert_routes_publish(capacity, tokens, routes_per_token, expert_count,
                        record_rows, ids, ranks, tasks, population, expert);
}
