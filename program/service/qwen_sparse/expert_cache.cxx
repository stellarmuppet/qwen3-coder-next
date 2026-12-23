// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Logical route IDs are token * selections + rank. Both contractions share
// those IDs and the corresponding physical expert. A cached layer binds a
// window starting at its own retained rows. Overflow begins distance * quota
// rows into the window. A separate overflow binding immediately follows the
// current layer, so its distance is one.

#include "../service.h"

#include "../../model/model_math.h"

#include <loomcxx/target.h>

struct ExpertRecordExtent {
  Index records;
  Index fields;
  Offset bytes;
};

struct ExpertRoutesExtent {
  Index records;
  Index fields;
  Offset bytes;
};

[[loom::pure]] [[loom::symbol("expert_routes_extent")]] ExpertRoutesExtent
expert_routes_extent(Index capacity, Index routes_per_token, Index experts,
                     Index record_rows);
[[loom::symbol("expert_routes_group")]] void expert_routes_group(
    Index capacity, Index tokens, Index routes_per_token, Index expert_count,
    Index record_rows, Bytes ids, Bytes ranks, Bytes tasks);
[[loom::symbol("expert_cache_commit")]] void expert_cache_commit(Bytes state);
[[loom::symbol("expert_cache_routes")]] void expert_cache_routes(
    Index capacity, Index tokens, Index routes_per_token, Index keys,
    Index record_rows, Index layer, Index layers, Index retained, Bytes state,
    Bytes ids, bool grouped, Bytes ranks, Bytes tasks);
[[loom::symbol("expert_cache_fill")]] void expert_cache_fill(
    Index keys, Index slots, Offset gate_bytes, Offset up_bytes,
    Offset down_bytes, Bytes state, Bytes src_g, Bytes src_u, Bytes src_d,
    Bytes dst_g, Bytes dst_u, Bytes dst_d);
[[loom::symbol("expert_cache_fill_split")]] void expert_cache_fill_split(
    Index keys, Index slots, Offset gate_bytes, Offset up_bytes,
    Offset down_bytes, Bytes state, Bytes src_g, Bytes src_u, Bytes src_d,
    Bytes dst_g, Bytes dst_u, Bytes dst_d, Index split, Bytes spill_g,
    Bytes spill_u, Bytes spill_d);

// A cohort can touch at most one slot per key, even with repeated routes.
[[loom::pure, loom::inline, loom::symbol("expert_record_extent")]]
ExpertRecordExtent expert_record_extent(Index capacity, Index record_rows) {
  QwenExperts experts = qwen_experts();
  Index experts_n = experts.experts;
  Index selected = experts.routes;
  Index channels = experts.channels;
  (void)channels;
  ExpertRoutesExtent extent =
      expert_routes_extent(capacity, selected, experts_n, record_rows);
  return {extent.records, extent.fields, extent.bytes};
}

static loom::kernel::configuration configure_expert_routes(
    bool neural_enabled) {
  QwenExperts experts = qwen_experts();
  Index threads = experts.experts;
  Index c1_index{1};
  Index c0_index{0};
  Index active_groups = neural_enabled ? c1_index : c0_index;
  return {{loom::index::cast<unsigned>(active_groups), 1u, 1u},
          {loom::index::cast<unsigned>(threads), 1u, 1u}};
}

[[loom::kernel(configure_expert_routes),
  loom::symbol("expert_routes")]]
void expert_routes(Index record_rows_arg, Bytes epoch_arg, Bytes ids_arg,
                   Bytes ranks_arg, Bytes tasks_arg) {
  loom::assume(loom::predicate::range(record_rows_arg, 4, 256));
  Index record_rows = record_rows_arg;
  Bytes epoch = loom::buffer::assume::noalias(epoch_arg);
  Bytes ids = loom::buffer::assume::noalias(ids_arg);
  Bytes ranks = loom::buffer::assume::noalias(ranks_arg);
  Bytes tasks = loom::buffer::assume::noalias(tasks_arg);
  Index capacity = flash_next_token_count;
  Index tokens = read_epoch_token_count(epoch, capacity);
  QwenExperts experts = qwen_experts();
  Index experts_n = experts.experts;
  Index selected = experts.routes;
  expert_routes_group(capacity, tokens, selected, experts_n, record_rows, ids,
                      ranks, tasks);
}

static loom::kernel::configuration configure_cache_routes(bool enabled) {
  QwenExperts experts = qwen_experts();
  Index keys = experts.experts;
  Index c0{0};
  Index c1{1};
  Index groups = enabled ? c1 : c0;
  return {{loom::index::cast<unsigned>(groups), 1u, 1u},
          {loom::index::cast<unsigned>(keys), 1u, 1u}};
}

[[loom::kernel(configure_cache_routes),
  loom::symbol("flash_next_cache_routes")]]
void flash_next_cache_routes(Index distance, Bytes state, Bytes epoch,
                             Bytes ids, Bytes ranks, Bytes tasks) {
  Index capacity = flash_next_token_count;
  Index tokens = read_epoch_token_count(epoch, capacity);
  Index verification = flash_next_verification_width;
  QwenExpertRecords records = qwen_expert_records(tokens, verification);
  bool grouped = records.grouped;
  Index rows = records.rows;
  QwenExpertBounds bounds = qwen_expert_bounds();
  Index retained = bounds.quota;
  Index slots = bounds.slots;
  (void)slots;
  QwenExperts experts = qwen_experts();
  Index keys = experts.experts;
  Index selected = experts.routes;
  Index c0{0};
  expert_cache_routes(capacity, tokens, selected, keys, rows, c0, distance,
                      retained, state, ids, grouped, ranks, tasks);
}

// The command binds the exact packed size of each projection. One transfer
// kernel handles all layers without decoding or repacking.
static loom::kernel::configuration configure_cache_fill(bool enabled) {
  Index c0{0};
  Index c1{1};
  Index width{256};
  Index workers = enabled ? width : c0;
  return {{loom::index::cast<unsigned>(workers), 1u, 1u},
          {loom::index::cast<unsigned>(width), 1u, 1u}};
}

[[loom::kernel(configure_cache_fill),
  loom::symbol("flash_next_cache_fill")]]
void flash_next_cache_fill(Index gate_bytes, Index down_bytes, Bytes state,
                           Bytes src_gate, Bytes src_up, Bytes src_down,
                           Bytes gate, Bytes up, Bytes down) {
  QwenExperts experts = qwen_experts();
  Index keys = experts.experts;
  QwenExpertBounds bounds = qwen_expert_bounds();
  Index retained = bounds.quota;
  Index slots = bounds.slots;
  (void)retained;
  QwenExpertStrides strides = qwen_expert_strides(gate_bytes, down_bytes);
  Offset gs = strides.gate_bytes;
  Offset ds = strides.down_bytes;
  expert_cache_fill(keys, slots, gs, gs, ds, state, src_gate, src_up, src_down,
                    gate, up, down);
}

// With a separately bound overflow, cache_routes receives distance one.
// Each kernel sees just this layer's prefix followed by the temporary slots.
[[loom::kernel(configure_cache_fill),
  loom::symbol("flash_next_cache_fill_split")]]
void flash_next_cache_fill_split(
    Index gate_bytes, Index down_bytes, Bytes state, Bytes src_gate,
    Bytes src_up, Bytes src_down, Bytes gate, Bytes up, Bytes down,
    Bytes spill_g, Bytes spill_u, Bytes spill_d) {
  QwenExperts experts = qwen_experts();
  Index keys = experts.experts;
  QwenExpertBounds bounds = qwen_expert_bounds();
  Index retained = bounds.quota;
  Index slots = bounds.slots;
  QwenExpertStrides strides = qwen_expert_strides(gate_bytes, down_bytes);
  Offset gs = strides.gate_bytes;
  Offset ds = strides.down_bytes;
  expert_cache_fill_split(keys, slots, gs, gs, ds, state, src_gate, src_up,
                          src_down, gate, up, down, retained, spill_g, spill_u,
                          spill_d);
}

// A workgroup owns every eight-channel block of one output row. Traversal
// reuses that ownership across live tokens without splitting rows across
// groups.
static loom::kernel::configuration configure_experts_combine(
    Index workload_count) {
  Index groups{1};
  Index units = loom::target::execution::unit_count();
  Index workers = flash_next_token_workers(workload_count, groups, units);
  QwenDimensions dims = qwen_dimensions();
  Index features = dims.hidden / Index{8};
  return {{loom::index::cast<unsigned>(groups),
           loom::index::cast<unsigned>(workers), 1u},
          {loom::index::cast<unsigned>(features), 1u, 1u}};
}

[[loom::kernel(configure_experts_combine),
  loom::symbol("experts_combine")]]
void experts_combine(Bytes directory, int publish, Bytes span_arg,
                     Bytes experts_arg, Bytes weights_arg, Bytes shared_arg,
                     Bytes gate_arg, Bytes output_arg) {
  // Publishing from the consumer keeps interrupted refills cold. A
  // deployment with no cache specializes away even the flag test.
  QwenExpertBounds bounds = qwen_expert_bounds();
  Index retained = bounds.quota;
  Index slots = bounds.slots;
  (void)slots;
  Index none{0};
  bool has_cache = retained != none;
  int c0_flag = 0;
  bool placed = publish != c0_flag;
  bool commit = has_cache && placed;
  if (commit) {
    expert_cache_commit(directory);
  }
  Bytes span = loom::buffer::assume::noalias(span_arg);
  Bytes experts = loom::buffer::assume::noalias(experts_arg);
  Bytes weights = loom::buffer::assume::noalias(weights_arg);
  Bytes shared = loom::buffer::assume::noalias(shared_arg);
  Bytes gate = loom::buffer::assume::noalias(gate_arg);
  Bytes output = loom::buffer::assume::noalias(output_arg);
  QwenExperts shape = qwen_experts();
  Index selected = shape.routes;
  QwenDimensions dims = qwen_dimensions();
  Index features = dims.hidden / Index{8};
  Index tokens = flash_next_token_count;
  Index end = read_epoch_token_count(span, tokens);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.y);
  for (Index token = worker; token < end; token = token + workers) {
    loom::assume(loom::predicate::ge(token, 0) &&
                 loom::predicate::lt(token, end));
    Index feature = static_cast<Index>(loom::kernel::workitem::id.x);
    Index c0{0};
    Index c1{1};
    Offset origin{0};
    auto experts_bf16 = loom::buffer::cast<std::bfloat16_t>(experts);
    auto experts_view =
        loom::buffer::view<loom::type::dynamic, loom::type::dynamic,
                           loom::type::dynamic, 8>(
            experts_bf16, origin, loom::type::indices{tokens, selected, features});
    auto weights_f32 = loom::buffer::cast<float>(weights);
    auto weights_view = loom::buffer::view<loom::type::dynamic,
                                           loom::type::dynamic>(
        weights_f32, origin, loom::type::indices{tokens, selected});
    auto shared_bf16 = loom::buffer::cast<std::bfloat16_t>(shared);
    auto shared_view = loom::buffer::view<loom::type::dynamic,
                                          loom::type::dynamic, 8>(
        shared_bf16, origin, loom::type::indices{tokens, features});
    auto gate_f32 = loom::buffer::cast<float>(gate);
    auto gate_view = loom::buffer::view<loom::type::dynamic>(
        gate_f32, origin, loom::type::indices{tokens});
    auto output_bf16 = loom::buffer::cast<std::bfloat16_t>(output);
    auto output_view = loom::buffer::view<loom::type::dynamic,
                                          loom::type::dynamic, 8>(
        output_bf16, origin, loom::type::indices{tokens, features});
    Float8 routed = Float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (Index slot = c0; slot < selected; slot = slot + c1) {
      BFloat8 stored = loom::vector::load<BFloat8>(
          experts_view, loom::type::indices{token, slot, feature, c0});
      Float8 values = loom::convert<Float8>(stored);
      float weight = loom::view::load(weights_view, token, slot);
      Float8 weight_vector = weight;
      routed = loom::vector::fmaf(values, weight_vector, routed);
    }
    BFloat8 shared_stored = loom::vector::load<BFloat8>(
        shared_view, loom::type::indices{token, feature, c0});
    Float8 shared_values = loom::convert<Float8>(shared_stored);
    float gate_value = loom::view::load(gate_view, token);
    Float8 gate_vector = gate_value;
    Float8 sum = loom::vector::fmaf(shared_values, gate_vector, routed);
    BFloat8 packed = loom::convert<BFloat8>(sum);
    loom::vector::store(packed, output_view,
                        loom::type::indices{token, feature, c0});
  }
}
