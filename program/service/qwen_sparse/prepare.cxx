// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Cold preparation and text-v2 storage layout for Qwen3-Coder-Next-FP8.

#include "../service.h"

struct ControlContextValue {
  long long packet_capacity;
  Offset provider_origin;
};

struct ControlResizeValue {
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

struct StorageValues {
  Bytes allocations;
  Bytes views;
  Bytes target_origins;
  Bytes draft_origins;
  Bytes geometry;
};

struct ResizeStateValues {
  Bytes grown;
  Bytes allocations;
  Bytes views;
  Bytes target_origins;
  Bytes draft_origins;
  Bytes geometry;
};

struct PrepareValues {
  long long prefill;
  int shared_stages;
  Bytes state;
  ConstBytes terminal;
  Bytes allocations;
  Bytes views;
  Bytes target_origins;
  Bytes draft_origins;
  Bytes geometry;
};

[[loom::symbol("qwen38.padded_tokens")]] long long padded_tokens(
    long long tokens);
[[loom::symbol("qwen38.control_create")]] Bytes control_create(
    long long packet_capacity, long long feedback_capacity, long long context,
    long long pool, long long rows, long long pins, bool packed, bool enabled,
    bool dflash, Offset provider_bytes);
[[loom::symbol("qwen38.control_resize")]] ControlResizeValue control_resize(
    Bytes state, long long rows);
[[loom::symbol("qwen38.control_context")]] ControlContextValue control_context(
    Bytes state);
[[loom::symbol("qwen38.allocation")]] void allocation(Bytes records,
                                                      Index slot,
                                                      long long bytes,
                                                      long long initial_zero_bytes);
[[loom::symbol("qwen38.row_view")]] void row_view(
    Bytes records, Index row_count, Index row, Index slot, long long offset,
    long long length);

[[loom::import("input")]] void require(int condition, ConstBytes diagnostic);
[[loom::import("prepare")]] int stage(ConstBytes root, long long tag);
[[loom::import("prepare")]] void config_i64(int stage, ConstBytes key,
                                            long long value);
[[loom::import("prepare")]] int source_scope(ConstBytes scope);
[[loom::import("prepare")]] void parameter(int stage, int binding, int input,
                                           int source, ConstBytes policy);
[[loom::import("prepare")]] void host_parameter(int stage, int binding,
                                                int input, int source,
                                                ConstBytes policy);

// Build all storage records for the resident arena, paged KV cache, metadata,
// row tables, and expert cache. Allocation 0 holds persistent hidden rows then
// expert-cache directories and banks; allocation 1 holds paged KV planes then
// per-row private state slots.
[[loom::symbol("qwen38.storage")]]
StorageValues text_storage(long long packet_capacity_arg,
                           long long feedback_capacity, long long context,
                           long long pool, long long rows_arg, long long pins,
                           bool packed, bool enabled, bool dflash) {
  Index origin{0};
  Offset o0{0};
  Index c0{0};
  Index c1{1};
  Index c2{2};
  Index c3{3};
  Index c4{4};
  Index c5{5};
  Index c6{6};
  Index c7{7};
  Index c8{8};
  Index c10{10};
  Index c11{11};
  Index c12{12};
  Index c36{36};
  Index c64{64};
  Index c2048{2048};
  Index c256{256};
  Index c4352{4352};
  Offset c4096o{4096};
  Offset c2048o{2048};
  Offset c24576o{24576};
  Offset c2146304o{2146304};
  Offset c131072o{131072};
  Offset c13312o{13312};
  Offset c851968o{851968};
  Offset c786432o{786432};
  Offset c256o{256};
  Offset c64o{64};
  Offset c40o{40};
  Offset c4o{4};
  Offset c8o{8};
  Offset c24o{24};
  long long c0_i64 = 0;
  long long c1_i64 = 1;
  long long c2_i64 = 2;
  long long c4_i64 = 4;
  long long c8_i64 = 8;
  long long c12_i64 = 12;
  long long c40_i64 = 40;
  long long c64_i64 = 64;
  long long c256_i64 = 256;
  long long c4096_i64 = 4096;
  long long c24576_i64 = 24576;
  int c64_i32 = 64;
  int c0_i32 = 0;
  loom::assume(loom::predicate::range(rows_arg, 1, 2147483647LL));
  long long rows = rows_arg;
  loom::assume(loom::predicate::range(packet_capacity_arg, 2, 2147483646LL));
  long long packet_capacity = packet_capacity_arg;
  Index row_count = loom::index::cast(rows);
  Index packet_index = loom::index::cast(packet_capacity);
  Index context_index = loom::index::cast(context);
  Index pool_index = loom::index::cast(pool);
  // Allocation 0: activation stream + expert cache.
  Offset activation_bytes = loom::index::scale(packet_index, c4096o);
  Index host_layers = qwen_coder_host_layers;
  Index retained = qwen_coder_retained;
  QwenCacheExtent cache = qwen_cache_extent(host_layers, retained);
  Offset residual_bytes = activation_bytes + cache.total_bytes;
  Offset residual_clear = activation_bytes + cache.directory_bytes;
  // Allocation 1: paged KV planes + private row slots.
  Offset gdn_bytes = loom::index::scale(c36, c2146304o);
  Offset attention_offset = c256o + gdn_bytes;
  Offset tokens_offset = c256o + gdn_bytes;
  Offset progress_offset = attention_offset + c2048o;
  Offset row_stride_final = progress_offset + c256o;
  bool pinned = pins != c0_i64;
  long long owners = rows + pins;
  long long with_writers = owners + rows;
  long long state_slots_i64 = pinned ? with_writers : rows;
  Index state_slots = loom::index::cast(state_slots_i64);
  // Eight-bit KV cache: 12 layers x 69,632 B per 64-token page, padded to
  // 13 x 64 KiB per page so every virtual-mapping range is aligned. Each layer
  // plane keeps 32 KiB K codes, 32 KiB V codes, 2 KiB per-token V scales, and
  // 2 KiB page-level per-channel affine K scales/zeros.
  Offset pool_bytes = loom::index::scale(pool_index, c13312o);
  Offset row_bytes = loom::index::scale(state_slots, row_stride_final);
  Offset arena_bytes = pool_bytes + row_bytes;
  // Metadata and output roots.
  Offset packet_extent = qwen38_packet_bytes(packet_index);
  long long metadata_bytes = loom::offset::cast<long long>(packet_extent);
  Offset origin_bytes = loom::index::scale(row_count, c40o);
  Index blocks_per_row = context_index / c64;
  Offset map_bytes_real = loom::index::scale(blocks_per_row, c4o);
  Offset map_total_row = loom::index::scale(row_count, map_bytes_real);
  // BF16 K staging for each row's currently filling page follows the origin
  // table and page maps in the separately backed row-table root.
  Offset staging_bytes = loom::index::scale(row_count, c786432o);
  Offset table_bytes = origin_bytes + map_total_row + staging_bytes;
  Offset token_bytes_i = loom::index::scale(packet_index, c8o);
  Offset output_bytes_i = loom::index::scale(packet_index, c4o);
  long long token_bytes = loom::offset::cast<long long>(token_bytes_i);
  long long output_bytes = loom::offset::cast<long long>(output_bytes_i);
  long long origin_i64 = loom::offset::cast<long long>(origin_bytes);
  long long table_bytes_i64 = loom::offset::cast<long long>(table_bytes);
  Offset allocation_bytes{264};
  auto* allocations_ptr =
      loom::buffer::alloca<loom::memory_space::private_, 8>(allocation_bytes);
  Bytes allocations = loom::buffer::root(allocations_ptr);
  for (Index slot = c0; slot < c11; slot = slot + c1) {
    allocation(allocations, slot, c0_i64, c0_i64);
  }
  long long residual_bytes_i = loom::offset::cast<long long>(residual_bytes);
  long long residual_clear_i = loom::offset::cast<long long>(residual_clear);
  allocation(allocations, c0, residual_bytes_i, residual_clear_i);
  long long arena_bytes_i = loom::offset::cast<long long>(arena_bytes);
  allocation(allocations, c1, arena_bytes_i, c0_i64);
  allocation(allocations, c2, metadata_bytes, c0_i64);
  allocation(allocations, c3, table_bytes_i64, c0_i64);
  allocation(allocations, c4, token_bytes, c0_i64);
  allocation(allocations, c5, output_bytes, c0_i64);
  // Row-private views: control, attention (empty when pooled), tokens, progress.
  Offset view_stride{64};
  Offset view_bytes = loom::index::scale(row_count, view_stride);
  auto* views_ptr =
      loom::buffer::alloca<loom::memory_space::private_, 8>(view_bytes);
  Bytes views = loom::buffer::root(views_ptr);
  auto* draft_origins_ptr =
      loom::buffer::alloca<loom::memory_space::private_, 8>(origin_bytes);
  Bytes draft_origins = loom::buffer::root(draft_origins_ptr);
  loom::buffer::fill(c0_i32, draft_origins, o0, origin_bytes);
  auto* target_origins_ptr =
      loom::buffer::alloca<loom::memory_space::private_, 8>(origin_bytes);
  Bytes target_origins = loom::buffer::root(target_origins_ptr);
  auto target_i64 = loom::buffer::cast<long long>(target_origins);
  auto target = loom::buffer::view<loom::type::dynamic, 5>(
      target_i64, o0, loom::type::indices{row_count});
  long long pool_bytes_i = loom::offset::cast<long long>(pool_bytes);
  long long gdn_off_i = loom::offset::cast<long long>(c256o);
  long long row_stride_i = loom::offset::cast<long long>(row_stride_final);
  long long map_base_i = loom::offset::cast<long long>(origin_bytes);
  long long map_row_step_i = loom::offset::cast<long long>(map_bytes_real);
  for (Index i = c0; i < row_count; i = i + c1) {
    long long row_i64 = loom::index::cast<long long>(i);
    long long relative = row_i64 * row_stride_i;
    long long base = pool_bytes_i + relative;
    long long gdn_base = base + gdn_off_i;
    loom::assume(loom::predicate::range(base, 0, 9223372036854775807LL));
    long long base_safe = base;
    Offset base_off = loom::offset::cast(base_safe);
    Offset tokens_abs = base_off + tokens_offset;
    Offset progress_abs = base_off + progress_offset;
    long long tokens_abs_i = loom::offset::cast<long long>(tokens_abs);
    long long progress_abs_i = loom::offset::cast<long long>(progress_abs);
    long long c2048_len = 2048;
    long long c32_len = 32;
    row_view(views, row_count, i, c0, base, c12_i64);
    row_view(views, row_count, i, c1, gdn_base, c0_i64);
    row_view(views, row_count, i, c2, tokens_abs_i, c2048_len);
    row_view(views, row_count, i, c3, progress_abs_i, c32_len);
    long long map_off = row_i64 * map_row_step_i;
    long long map_base = map_base_i + map_off;
    loom::view::store(gdn_base, target, i, Index{0});
    loom::view::store(gdn_base, target, i, Index{1});
    loom::view::store(c0_i64, target, i, Index{2});
    loom::view::store(c0_i64, target, i, Index{3});
    loom::view::store(map_base, target, i, Index{4});
  }
  // Geometry: 8 header words + one 40-byte cache region record. The region
  // has one packed plane whose 64-token block spans all 12 attention layers.
  Offset geometry_bytes{104};
  auto* geometry_ptr =
      loom::buffer::alloca<loom::memory_space::private_, 8>(geometry_bytes);
  Bytes geometry = loom::buffer::root(geometry_ptr);
  auto geometry_i64 = loom::buffer::cast<long long>(geometry);
  auto gh = loom::buffer::view<8>(geometry_i64, o0, {});
  auto region = loom::buffer::view<5>(geometry_i64, c64o, {});
  Index feedback_index = loom::index::cast(feedback_capacity);
  Offset feedback_bytes = qwen38_feedback_bank_bytes(feedback_index);
  long long feedback_i64 = loom::offset::cast<long long>(feedback_bytes);
  Offset slot_origin = pool_bytes + c256o;
  long long slot_origin_i64 = loom::offset::cast<long long>(slot_origin);
  long long slot_len_i64 = loom::offset::cast<long long>(gdn_bytes);
  long long slot_count_i64 = loom::index::cast<long long>(state_slots);
  long long page_bytes_i64 = loom::offset::cast<long long>(c851968o);
  long long c12_i64b = 12;
  long long c1_i64b = 1;
  loom::view::store(c64_i64, gh, Index{0});
  loom::view::store(origin_i64, gh, Index{1});
  loom::view::store(c0_i64, gh, Index{2});
  loom::view::store(feedback_i64, gh, Index{3});
  loom::view::store(slot_origin_i64, gh, Index{4});
  loom::view::store(row_stride_i, gh, Index{5});
  loom::view::store(slot_len_i64, gh, Index{6});
  loom::view::store(slot_count_i64, gh, Index{7});
  loom::view::store(c1_i64b, region, Index{0});
  loom::view::store(c0_i64, region, Index{1});
  loom::view::store(c1_i64b, region, Index{2});
  loom::view::store(pool_bytes_i, region, Index{3});
  loom::view::store(page_bytes_i64, region, Index{4});
  return {allocations, views, target_origins, draft_origins, geometry};
}

LOOM_TEMPLATE_DEF(epoch_stages)
EpochStages qwen_epoch_stages(Bytes state, bool mixed, int token_count,
                              int span_count) {
  (void)mixed;
  (void)token_count;
  (void)span_count;
  ControlContextValue context_value = control_context(state);
  Offset provider_origin = context_value.provider_origin;
  auto state_i32 = loom::buffer::cast<int>(state);
  auto provider = loom::buffer::view<1>(state_i32, provider_origin, {});
  int target = loom::view::load(provider, Index{0});
  int c0 = 0;
  return {target, c0, c0, c0, c0};
}

[[loom::symbol("text_resize_state_v2")]]
ResizeStateValues text_resize_state_v2(Bytes state, long long rows) {
  ControlResizeValue grown_value = control_resize(state, rows);
  Bytes grown = grown_value.state;
  long long packet_capacity = grown_value.packet_capacity;
  long long feedback_capacity = grown_value.feedback_capacity;
  long long context = grown_value.context;
  long long pool = grown_value.pool;
  long long pins = grown_value.pins;
  bool packed = grown_value.packed;
  bool enabled = grown_value.enabled;
  bool dflash = grown_value.dflash;
  StorageValues storage = text_storage(
      packet_capacity, feedback_capacity, context, pool, rows, pins, packed,
      enabled, dflash);
  return {grown, storage.allocations, storage.views, storage.target_origins,
          storage.draft_origins, storage.geometry};
}

[[loom::symbol("text_prepare_v2")]]
PrepareValues text_prepare_v2(long long prefill, long long context,
                              long long pool, long long rows, long long pins,
                              int draft_depth, long long span_budget,
                              Bytes weights, Bytes options) {
  (void)weights;
  (void)options;
  Index c0{0};
  int c0_i32 = 0;
  int c1_i32 = 1;
  long long c0_i64 = 0;
  long long c1_i64 = 1;
  long long c64 = 64;
  long long c32768 = 32768;
  long long packet_capacity = padded_tokens(prefill);
  unsigned long long u_prefill = static_cast<unsigned long long>(prefill);
  unsigned long long u_context = static_cast<unsigned long long>(context);
  unsigned long long u_pool = static_cast<unsigned long long>(pool);
  unsigned long long u_span_budget = static_cast<unsigned long long>(span_budget);
  unsigned long long u_c0 = 0ULL;
  unsigned long long u_c1 = 1ULL;
  unsigned long long u_c64 = 64ULL;
  unsigned long long u_c32768 = 32768ULL;
  bool draft_ok = draft_depth == c0_i32;
  bool span_ok = u_span_budget > u_c0;
  bool pool_ok = u_pool > u_c0;
  unsigned long long pool_tail = u_pool % u_c64;
  bool pool_aligned = pool_tail == u_c0;
  unsigned long long context_tail = u_context % u_c64;
  bool context_aligned = context_tail == u_c0;
  bool small_enough = u_prefill <= u_c32768;
  bool positive = u_prefill > u_c0;
  bool a = draft_ok && span_ok;
  bool b = pool_ok && pool_aligned;
  bool c = context_aligned && small_enough;
  bool d = a && b;
  bool e = d && c;
  bool valid = e && positive;
  int condition = static_cast<int>(valid);
  auto diagnostic_ptr = loom::buffer::constant(
      "Qwen3-Coder-Next requires pooled packed epochs, draft depth zero, "
      "context and pool multiples of 64, and 1..32768 prefill tokens.");
  ConstBytes diagnostic = loom::buffer::root(diagnostic_ptr);
  require(condition, diagnostic);
  auto model_scope_ptr = loom::buffer::constant("model");
  ConstBytes model_scope = loom::buffer::root(model_scope_ptr);
  int model_source = source_scope(model_scope);
  Index host_layers = qwen_coder_host_layers;
  bool offloaded = host_layers != c0;
  auto resident_root_ptr =
      loom::buffer::constant("qwen_coder_target_resident");
  ConstBytes resident_root = loom::buffer::root(resident_root_ptr);
  auto placed_root_ptr = loom::buffer::constant("qwen_coder_target_placed");
  ConstBytes placed_root = loom::buffer::root(placed_root_ptr);
  ConstBytes root = offloaded ? placed_root : resident_root;
  int stage_value = stage(root, prefill);
  auto key_tokens =
      loom::buffer::root(loom::buffer::constant("flash_next.token_count"));
  auto key_spans =
      loom::buffer::root(loom::buffer::constant("flash_next.span_capacity"));
  auto key_context = loom::buffer::root(
      loom::buffer::constant("flash_next.context_capacity"));
  auto key_pool =
      loom::buffer::root(loom::buffer::constant("flash_next.pool_capacity"));
  auto key_packet =
      loom::buffer::root(loom::buffer::constant("qwen38.packet_capacity"));
  auto key_mixed =
      loom::buffer::root(loom::buffer::constant("runner.qwen38.mixed_inputs"));
  auto key_verify = loom::buffer::root(
      loom::buffer::constant("flash_next.verification_width"));
  auto key_dot =
      loom::buffer::root(loom::buffer::constant("flash_next.dot_packet"));
  auto key_rows =
      loom::buffer::root(loom::buffer::constant("qwen_coder.rows"));
  config_i64(stage_value, key_tokens, prefill);
  config_i64(stage_value, key_spans, span_budget);
  config_i64(stage_value, key_context, context);
  config_i64(stage_value, key_pool, pool);
  config_i64(stage_value, key_packet, packet_capacity);
  config_i64(stage_value, key_mixed, c0_i64);
  config_i64(stage_value, key_verify, c0_i64);
  config_i64(stage_value, key_dot, c0_i64);
  config_i64(stage_value, key_rows, rows);
  auto policy = loom::buffer::root(loom::buffer::constant("weights.loom"));
  if (offloaded) {
    parameter(stage_value, c0_i32, c0_i32, model_source, policy);
    host_parameter(stage_value, c1_i32, c0_i32, model_source, policy);
  } else {
    parameter(stage_value, c0_i32, c0_i32, model_source, policy);
  }
  unsigned long long feedback_capacity_u =
      u_span_budget > u_c1 ? u_span_budget : u_c1;
  long long feedback_capacity =
      static_cast<long long>(feedback_capacity_u);
  bool true_value = true;
  bool false_value = false;
  Offset provider_bytes{8};
  Bytes state = control_create(
      packet_capacity, feedback_capacity, context, pool, rows, pins,
      true_value, false_value, false_value, provider_bytes);
  ControlContextValue context_value = control_context(state);
  Offset provider_origin = context_value.provider_origin;
  auto state_i32 = loom::buffer::cast<int>(state);
  auto provider_view =
      loom::buffer::view<1>(state_i32, provider_origin, {});
  loom::view::store(stage_value, provider_view, Index{0});
  StorageValues storage = text_storage(
      packet_capacity, feedback_capacity, context, pool, rows, pins,
      true_value, false_value, false_value);
  auto terminal = loom::buffer::root(loom::buffer::constant("<|im_end|>"));
  int shared_stages = 0;
  return {prefill, shared_stages, state, terminal, storage.allocations,
          storage.views, storage.target_origins, storage.draft_origins,
          storage.geometry};
}
