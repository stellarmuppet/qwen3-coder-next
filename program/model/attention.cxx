// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Full GQA attention with 16 query / 2 KV heads, head dim 256, centered q/k
// RMSNorm, partial 64-channel NeoX RoPE (theta 5,000,000), causal softmax over
// paged KV rows, and sigmoid query gating.

#include "model_math.h"

#include <loomcxx/buffer.h>
#include <loomcxx/kernel.h>
#include <loomcxx/math.h>
#include <loomcxx/vector.h>
#include <loomcxx/view.h>

#include <stdfloat>

struct OnlineState {
  float max_value;
  float sum_value;
  Float8 acc;
};

static LOOM_INLINE float qwen_rope_combine(bool low_half, float own,
                                           float other) {
  if (low_half) {
    return own - other;
  }
  return other + own;
}

template <class ScratchView>
static LOOM_INLINE float qwen_norm_rope(float value, float weight, Index lane,
                                        float position,
                                        ScratchView scratch) {
  float sum = loom::kernel::workgroup::reduce::addf(value * value);
  float mean = sum / 256.0f;
  float biased = mean + 9.9999999999999995e-07f;
  float inverse = loom::scalar::approximate::rsqrtf(biased);
  float n0 = value * inverse;
  float normed = n0 * weight;
  loom::view::store(normed, scratch, lane);
  loom::kernel::workgroup::barrier();
  bool rotates = loom::index::ult(lane, Index{64});
  if (!rotates) {
    return normed;
  }
  bool low_half = loom::index::ult(lane, Index{32});
  Index partner0 = low_half ? lane + Index{32} : lane - Index{32};
  Index pair0 = low_half ? lane : partner0;
  loom::assume(loom::predicate::range(partner0, 0, 255));
  loom::assume(loom::predicate::range(pair0, 0, 31));
  float partner_value = loom::view::load(scratch, partner0);
  int pair_i32 = loom::index::cast<int>(pair0);
  float pair_f = static_cast<float>(static_cast<unsigned int>(pair_i32));
  float logfreq = pair_f * -0.4820296396999492f;
  float frequency = loom::scalar::approximate::expf(logfreq);
  float angle = position * frequency;
  float sine = loom::scalar::approximate::sinf(angle);
  float cosine = loom::scalar::approximate::cosf(angle);
  float own = normed * cosine;
  float other = partner_value * sine;
  return qwen_rope_combine(low_half, own, other);
}

static LOOM_INLINE OnlineState qwen_online_update(Float8 q_vec, Float8 k_vec,
                                                  Float8 v_vec,
                                                  OnlineState state) {
  Float8 products = q_vec * k_vec;
  float partial = loom::vector::reduce::addf(products, 0.0f);
  float dot = loom::kernel::subgroup::reduce::addf(partial);
  float score = dot * 0.0625f;
  bool greater = score > state.max_value;
  float newmax = greater ? score : state.max_value;
  float old_diff = state.max_value - newmax;
  float corr = loom::scalar::approximate::expf(old_diff);
  float new_diff = score - newmax;
  float weight = loom::scalar::approximate::expf(new_diff);
  Float8 corr_vec = corr;
  Float8 weight_vec = weight;
  Float8 scaled_acc = state.acc * corr_vec;
  Float8 new_acc = loom::vector::fmaf(weight_vec, v_vec, scaled_acc);
  float scaled_sum = state.sum_value * corr;
  float new_sum = scaled_sum + weight;
  return {newmax, new_sum, new_acc};
}

// --- Attention preparation ------------------------------------------------

static loom::kernel::configuration configure_attn_q_prepare(
    Index active_tokens) {
  auto capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(active_tokens, 0, capacity));
  Index total = active_tokens * Index{16};
  Index capped = loom::index::min(total, Index{256});
  Index workers = loom::index::max(capped, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {256u, 1u, 1u}};
}

[[loom::kernel(configure_attn_q_prepare),
  loom::symbol("qwen_coder_attn_q_prepare")]]
void qwen_attn_q_prepare(
    loom::type::buffer<int> epoch,
    loom::type::buffer<const std::bfloat16_t> projection,
    loom::type::buffer<const float> norm_weight,
    loom::type::buffer<std::bfloat16_t> query,
    loom::type::buffer<std::bfloat16_t> gate,
    loom::type::buffer<const int> mapping) {
  auto capacity = flash_next_token_count;
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index tokens = loom::index::cast(word);
  loom::assume(loom::predicate::range(tokens, 0, capacity));
  Index total = tokens * Index{16};
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane_raw = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(lane_raw, 0, 255));
  Index lane = lane_raw;

  auto proj = loom::buffer::view<loom::type::dynamic, 8192>(
      projection, loom::type::indices{capacity});
  auto weights = loom::buffer::view<256>(norm_weight, {});
  auto qout = loom::buffer::view<loom::type::dynamic, 4096>(
      query, loom::type::indices{capacity});
  auto gout = loom::buffer::view<loom::type::dynamic, 4096>(
      gate, loom::type::indices{capacity});
  auto map = loom::buffer::view<loom::type::dynamic, 4>(
      mapping, loom::type::indices{capacity});
  auto* scratch_shared = loom::buffer::alloca<float,
                                              loom::memory_space::workgroup,
                                              16>(256u);
  auto scratch = loom::buffer::view<256>(scratch_shared, {});

  for (Index task = worker; task < total; task = task + workers) {
    Index current = task;
    loom::assume(loom::predicate::range(current, 0, total));
    Index tok = current / Index{16};
    Index head = current % Index{16};
    loom::assume(loom::predicate::ge(tok, 0) &&
                 loom::predicate::lt(tok, capacity));
    loom::assume(loom::predicate::ge(head, 0) &&
                 loom::predicate::lt(head, Index{16}));
    Index head_proj = head * Index{512};
    Index q_index = head_proj + lane;
    loom::assume(loom::predicate::ge(q_index, 0) &&
                 loom::predicate::lt(q_index, Index{8192}));
    Index g_index = q_index + Index{256};
    loom::assume(loom::predicate::ge(g_index, 0) &&
                 loom::predicate::lt(g_index, Index{8192}));
    auto q_raw = loom::view::load(proj, tok, q_index);
    auto g_raw = loom::view::load(proj, tok, g_index);
    float qf = static_cast<float>(q_raw);
    float gf = static_cast<float>(g_raw);
    int pos_word = loom::view::load(map, tok, Index{3});
    float position = static_cast<float>(pos_word);
    float weight = loom::view::load(weights, lane);
    float rotated = qwen_norm_rope(qf, weight, lane, position, scratch);
    Index out_idx = head * Index{256} + lane;
    loom::assume(loom::predicate::ge(out_idx, 0) &&
                 loom::predicate::lt(out_idx, Index{4096}));
    loom::view::store(static_cast<std::bfloat16_t>(rotated), qout, tok,
                      out_idx);
    float gsig = loom::scalar::approximate::logisticf(gf);
    loom::view::store(static_cast<std::bfloat16_t>(gsig), gout, tok, out_idx);
    loom::kernel::workgroup::barrier();
  }
}

static loom::kernel::configuration configure_attn_kv_prepare(
    Index active_tokens) {
  auto capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(active_tokens, 0, capacity));
  Index total = active_tokens * Index{2};
  Index capped = loom::index::min(total, Index{256});
  Index workers = loom::index::max(capped, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {256u, 1u, 1u}};
}

[[loom::kernel(configure_attn_kv_prepare),
  loom::symbol("qwen_coder_attn_kv_prepare")]]
void qwen_attn_kv_prepare(
    loom::type::buffer<int> epoch,
    loom::type::buffer<const std::bfloat16_t> key_projection,
    loom::type::buffer<const std::bfloat16_t> value_projection,
    loom::type::buffer<const float> norm_weight,
    loom::type::buffer<unsigned char> state,
    loom::type::buffer<unsigned char> rows,
    loom::type::buffer<const int> mapping, Offset plane_origin) {
  auto capacity = flash_next_token_count;
  auto context = flash_next_context_capacity;
  auto pool = flash_next_pool_capacity;
  auto row_count = qwen_coder_rows;
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index tokens = loom::index::cast(word);
  loom::assume(loom::predicate::range(tokens, 0, capacity));
  Index total = tokens * Index{2};
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane_raw = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(lane_raw, 0, 255));
  Index lane = lane_raw;

  auto kproj = loom::buffer::view<loom::type::dynamic, 512>(
      key_projection, loom::type::indices{capacity});
  auto vproj = loom::buffer::view<loom::type::dynamic, 512>(
      value_projection, loom::type::indices{capacity});
  auto weights = loom::buffer::view<256>(norm_weight, {});
  auto cache_bf16 = loom::buffer::cast<std::bfloat16_t>(state);
  auto cache = loom::buffer::view<loom::type::dynamic, 1024>(
      cache_bf16, plane_origin, loom::type::indices{pool});
  auto rows_i64 = loom::buffer::cast<long long>(rows);
  auto rows_i32 = loom::buffer::cast<int>(rows);
  auto row_table = loom::buffer::view<loom::type::dynamic, 5>(
      rows_i64, loom::type::indices{row_count});
  auto map = loom::buffer::view<loom::type::dynamic, 4>(
      mapping, loom::type::indices{capacity});
  auto* scratch_shared = loom::buffer::alloca<float,
                                              loom::memory_space::workgroup,
                                              16>(256u);
  auto scratch = loom::buffer::view<256>(scratch_shared, {});
  Index blocks_per_row = context / Index{64};
  Index block_count = pool / Index{64};

  for (Index task = worker; task < total; task = task + workers) {
    Index current = task;
    loom::assume(loom::predicate::range(current, 0, total));
    Index tok = current / Index{2};
    Index head = current % Index{2};
    loom::assume(loom::predicate::ge(tok, 0) &&
                 loom::predicate::lt(tok, capacity));
    loom::assume(loom::predicate::ge(head, 0) &&
                 loom::predicate::lt(head, Index{2}));
    Index head_base = head * Index{256};
    Index k_index = head_base + lane;
    loom::assume(loom::predicate::ge(k_index, 0) &&
                 loom::predicate::lt(k_index, Index{512}));
    auto k_raw = loom::view::load(kproj, tok, k_index);
    auto v_raw = loom::view::load(vproj, tok, k_index);
    float kf = static_cast<float>(k_raw);
    int source_word = loom::view::load(map, tok, Index{3});
    float position = static_cast<float>(source_word);
    float weight = loom::view::load(weights, lane);
    float rotated = qwen_norm_rope(kf, weight, lane, position, scratch);
    int pos_word = loom::view::load(map, tok, Index{0});
    Index pos = loom::index::cast(pos_word);
    loom::assume(loom::predicate::range(pos, 0, 262143));
    loom::assume(loom::predicate::ge(pos, 0));
    loom::assume(loom::predicate::lt(pos, context));
    int row_word = loom::view::load(map, tok, Index{1});
    Index row = loom::index::cast(row_word);
    loom::assume(loom::predicate::ge(row, 0));
    loom::assume(loom::predicate::lt(row, row_count));
    long long map_origin_word = loom::view::load(row_table, row, Index{4});
    long long map_origin_safe = map_origin_word;
    loom::assume(
        loom::predicate::range(map_origin_safe, 0, 9223372036854775807LL));
    Offset map_origin = loom::offset::cast(map_origin_safe);
    auto map_row = loom::buffer::view<loom::type::dynamic>(
        rows_i32, map_origin, loom::type::indices{blocks_per_row});
    Index logical_block = pos / Index{64};
    loom::assume(loom::predicate::ge(logical_block, 0));
    loom::assume(loom::predicate::lt(logical_block, blocks_per_row));
    Index within = pos % Index{64};
    int page_word = loom::view::load(map_row, logical_block);
    Index page = loom::index::cast(page_word);
    loom::assume(loom::predicate::ge(page, 0));
    loom::assume(loom::predicate::lt(page, block_count));
    Index phys = page * Index{64} + within;
    loom::assume(loom::predicate::ge(phys, 0));
    loom::assume(loom::predicate::lt(phys, pool));
    loom::view::store(static_cast<std::bfloat16_t>(rotated), cache, phys,
                      k_index);
    Index v_index = k_index + Index{512};
    loom::assume(loom::predicate::ge(v_index, 0));
    loom::assume(loom::predicate::lt(v_index, Index{1024}));
    loom::view::store(v_raw, cache, phys, v_index);
    loom::kernel::workgroup::barrier();
  }
}

static loom::kernel::configuration configure_attention(Index active_tokens) {
  auto capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(active_tokens, 0, capacity));
  Index total = active_tokens * Index{16};
  Index capped = loom::index::min(total, Index{256});
  Index workers = loom::index::max(capped, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {128u, 1u, 1u}};
}

[[loom::kernel(configure_attention), loom::symbol("qwen_coder_attention")]]
void qwen_attention(loom::type::buffer<int> epoch,
                    loom::type::buffer<const std::bfloat16_t> query,
                    loom::type::buffer<const std::bfloat16_t> gate,
                    loom::type::buffer<unsigned char> state,
                    loom::type::buffer<unsigned char> rows,
                    loom::type::buffer<const int> mapping, Offset plane_origin,
                    loom::type::buffer<std::bfloat16_t> output) {
  auto capacity = flash_next_token_count;
  auto context = flash_next_context_capacity;
  auto pool = flash_next_pool_capacity;
  auto row_count = qwen_coder_rows;
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index tokens = loom::index::cast(word);
  loom::assume(loom::predicate::range(tokens, 0, capacity));
  Index total = tokens * Index{16};
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane_raw = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(lane_raw, 0, 127));
  Index lane = lane_raw;
  Index d0 = lane + Index{128};

  auto qview = loom::buffer::view<loom::type::dynamic, 4096>(
      query, loom::type::indices{capacity});
  auto gview = loom::buffer::view<loom::type::dynamic, 4096>(
      gate, loom::type::indices{capacity});
  auto oview = loom::buffer::view<loom::type::dynamic, 4096>(
      output, loom::type::indices{capacity});
  auto cache_bf16 = loom::buffer::cast<std::bfloat16_t>(state);
  auto cache = loom::buffer::view<loom::type::dynamic, 1024>(
      cache_bf16, plane_origin, loom::type::indices{pool});
  auto rows_i64 = loom::buffer::cast<long long>(rows);
  auto rows_i32 = loom::buffer::cast<int>(rows);
  auto row_table = loom::buffer::view<loom::type::dynamic, 5>(
      rows_i64, loom::type::indices{row_count});
  auto map = loom::buffer::view<loom::type::dynamic, 4>(
      mapping, loom::type::indices{capacity});
  Index blocks_per_row = context / Index{64};
  Index block_count = pool / Index{64};

  for (Index task = worker; task < total; task = task + workers) {
    Index current = task;
    loom::assume(loom::predicate::range(current, 0, total));
    Index tok = current / Index{16};
    Index head = current % Index{16};
    loom::assume(loom::predicate::ge(tok, 0) &&
                 loom::predicate::lt(tok, capacity));
    loom::assume(loom::predicate::ge(head, 0) &&
                 loom::predicate::lt(head, Index{16}));
    Index head_base = head * Index{256};
    Index idx0 = head_base + lane;
    Index idx1 = head_base + d0;
    loom::assume(loom::predicate::ge(idx0, 0) &&
                 loom::predicate::lt(idx0, Index{4096}));
    loom::assume(loom::predicate::ge(idx1, 0) &&
                 loom::predicate::lt(idx1, Index{4096}));
    auto q0b = loom::view::load(qview, tok, idx0);
    auto q1b = loom::view::load(qview, tok, idx1);
    float q0 = static_cast<float>(q0b);
    float q1 = static_cast<float>(q1b);
    int pos_word = loom::view::load(map, tok, Index{0});
    Index pos = loom::index::cast(pos_word);
    loom::assume(loom::predicate::range(pos, 0, 262143));
    loom::assume(loom::predicate::ge(pos, 0));
    loom::assume(loom::predicate::lt(pos, context));
    int row_word = loom::view::load(map, tok, Index{1});
    Index row = loom::index::cast(row_word);
    loom::assume(loom::predicate::range(row, 0, 1023));
    loom::assume(loom::predicate::lt(row, row_count));
    long long map_origin_word = loom::view::load(row_table, row, Index{4});
    long long map_origin_safe = map_origin_word;
    loom::assume(
        loom::predicate::range(map_origin_safe, 0, 9223372036854775807LL));
    Offset map_origin = loom::offset::cast(map_origin_safe);
    auto map_row = loom::buffer::view<loom::type::dynamic>(
        rows_i32, map_origin, loom::type::indices{blocks_per_row});
    Index kv_head = head / Index{8};
    Index kv_base = kv_head * Index{256};
    Index k0_idx = kv_base + lane;
    Index k1_idx = kv_base + d0;
    loom::assume(loom::predicate::ge(k0_idx, 0) &&
                 loom::predicate::lt(k0_idx, Index{512}));
    loom::assume(loom::predicate::ge(k1_idx, 0) &&
                 loom::predicate::lt(k1_idx, Index{512}));
    Index v0_idx = k0_idx + Index{512};
    Index v1_idx = k1_idx + Index{512};
    loom::assume(loom::predicate::ge(v0_idx, 0) &&
                 loom::predicate::lt(v0_idx, Index{1024}));
    loom::assume(loom::predicate::ge(v1_idx, 0) &&
                 loom::predicate::lt(v1_idx, Index{1024}));
    Index count = pos + Index{1};
    float maxv = -loom::infinity();
    float sumv = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (Index key_pos = Index{0}; key_pos < count; key_pos = key_pos + Index{1}) {
      Index kp = key_pos;
      loom::assume(loom::predicate::ge(kp, 0));
      loom::assume(loom::predicate::lt(kp, context));
      Index lb = kp / Index{64};
      loom::assume(loom::predicate::ge(lb, 0));
      loom::assume(loom::predicate::lt(lb, blocks_per_row));
      Index off = kp % Index{64};
      int page_word = loom::view::load(map_row, lb);
      Index page = loom::index::cast(page_word);
      loom::assume(loom::predicate::ge(page, 0));
      loom::assume(loom::predicate::lt(page, block_count));
      Index phys = page * Index{64} + off;
      auto k0b = loom::view::load(cache, phys, k0_idx);
      auto k1b = loom::view::load(cache, phys, k1_idx);
      float k0 = static_cast<float>(k0b);
      float k1 = static_cast<float>(k1b);
      float partial = q0 * k0 + q1 * k1;
      float dot = loom::kernel::workgroup::reduce::addf(partial);
      float score = dot * 0.0625f;
      bool greater = score > maxv;
      float newmax = greater ? score : maxv;
      float old_diff = maxv - newmax;
      float corr = loom::scalar::approximate::expf(old_diff);
      float new_diff = score - newmax;
      float weight = loom::scalar::approximate::expf(new_diff);
      auto v0b = loom::view::load(cache, phys, v0_idx);
      auto v1b = loom::view::load(cache, phys, v1_idx);
      float v0 = static_cast<float>(v0b);
      float v1 = static_cast<float>(v1b);
      float a0s = acc0 * corr;
      float a0n = loom::scalar::fmaf(weight, v0, a0s);
      float a1s = acc1 * corr;
      float a1n = loom::scalar::fmaf(weight, v1, a1s);
      float s0 = sumv * corr;
      float s1 = s0 + weight;
      maxv = newmax;
      sumv = s1;
      acc0 = a0n;
      acc1 = a1n;
    }
    float out0 = acc0 / sumv;
    float out1 = acc1 / sumv;
    auto g0b = loom::view::load(gview, tok, idx0);
    auto g1b = loom::view::load(gview, tok, idx1);
    float g0 = static_cast<float>(g0b);
    float g1 = static_cast<float>(g1b);
    float mul0 = out0 * g0;
    float mul1 = out1 * g1;
    loom::view::store(static_cast<std::bfloat16_t>(mul0), oview, tok, idx0);
    loom::view::store(static_cast<std::bfloat16_t>(mul1), oview, tok, idx1);
  }
}

[[loom::symbol("qwen_coder_attention_splits"), loom::inline]]
Index qwen_attention_splits(Index tokens) {
  Index owners = tokens * Index{2};
  Index denom = loom::index::max(owners, Index{1});
  Index available = Index{128} / denom;
  Index capped = loom::index::min(available, Index{64});
  return loom::index::max(capped, Index{1});
}

[[loom::symbol("qwen_coder_attention_partial_slots"), loom::inline]]
Index qwen_attention_partial_slots(Index capacity) {
  Index twice = capacity * Index{2};
  return loom::index::max(twice, Index{128});
}

// --- BF16 paged attention partials and merge ------------------------------

static loom::kernel::configuration configure_attention_partial(
    Index active_tokens) {
  auto capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(active_tokens, 0, capacity));
  Index splits = qwen_attention_splits(active_tokens);
  Index owners = active_tokens * Index{2};
  Index total0 = owners * splits;
  Index total = total0;
  loom::assume(loom::predicate::range(total, 0, 2147483647));
  Index workers = loom::index::max(total, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {256u, 1u, 1u}};
}

[[loom::kernel(configure_attention_partial),
  loom::symbol("qwen_coder_attention_partial")]]
void qwen_attention_partial(
    loom::type::buffer<int> epoch,
    loom::type::buffer<const std::bfloat16_t> query,
    loom::type::buffer<unsigned char> state,
    loom::type::buffer<unsigned char> rows,
    loom::type::buffer<const int> mapping, Offset plane_origin,
    loom::type::buffer<unsigned char> partials)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  auto capacity = flash_next_token_count;
  auto context = flash_next_context_capacity;
  auto pool = flash_next_pool_capacity;
  auto row_count = qwen_coder_rows;
  Index slots = qwen_attention_partial_slots(capacity);
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index tokens = loom::index::cast(word);
  loom::assume(loom::predicate::range(tokens, 0, capacity));
  Index splits = qwen_attention_splits(tokens);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index owners = tokens * Index{2};
  Index total = owners * splits;
  bool active_worker = loom::index::ult(worker, total);
  Index thread_raw = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(thread_raw, 0, 255));
  Index thread = thread_raw;
  Index warp_raw = static_cast<Index>(loom::kernel::subgroup::id());
  loom::assume(loom::predicate::range(warp_raw, 0, 7));
  Index warp = warp_raw;
  Index lane_raw = static_cast<Index>(loom::kernel::subgroup::lane_id());
  loom::assume(loom::predicate::range(lane_raw, 0, 31));
  Index lane = lane_raw;
  Index dim = lane * Index{8};
  loom::assume(loom::predicate::lt(dim, Index{256}));

  auto qview = loom::buffer::view<loom::type::dynamic, 4096>(
      query, loom::type::indices{capacity});
  auto cache_bf16 = loom::buffer::cast<std::bfloat16_t>(state);
  auto cache = loom::buffer::view<loom::type::dynamic, 1024>(
      cache_bf16, plane_origin, loom::type::indices{pool});
  auto rows_i64 = loom::buffer::cast<long long>(rows);
  auto rows_i32 = loom::buffer::cast<int>(rows);
  auto row_table = loom::buffer::view<loom::type::dynamic, 5>(
      rows_i64, loom::type::indices{row_count});
  auto map = loom::buffer::view<loom::type::dynamic, 4>(
      mapping, loom::type::indices{capacity});
  auto partial_floats = loom::buffer::cast<float>(partials);
  auto partial_view = loom::buffer::view<loom::type::dynamic, 8, 258>(
      partial_floats, loom::type::indices{slots});
  Index blocks_per_row = context / Index{64};
  Index block_count = pool / Index{64};
  auto* k_shared = loom::buffer::alloca<std::bfloat16_t,
                                          loom::memory_space::workgroup, 16>(
      4224u);
  auto* v_shared = loom::buffer::alloca<std::bfloat16_t,
                                          loom::memory_space::workgroup, 16>(
      4224u);
  auto k_tile = loom::buffer::view<16, 264>(k_shared, {});
  auto v_tile = loom::buffer::view<16, 264>(v_shared, {});
  Float8 z8 = Float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float neginf = -loom::infinity();

  if (active_worker) {
    loom::assume(loom::predicate::range(worker, 0, total));
    Index owner = worker / splits;
    Index split = worker % splits;
    loom::assume(loom::predicate::range(split, 0, 63));
    Index kv_head = owner % Index{2};
    loom::assume(loom::predicate::range(kv_head, 0, 1));
    Index tok = owner / Index{2};
    loom::assume(loom::predicate::ge(tok, 0) &&
                 loom::predicate::lt(tok, capacity));
    Index head0 = kv_head * Index{8} + warp;
    loom::assume(loom::predicate::ge(head0, 0) &&
                 loom::predicate::lt(head0, Index{16}));
    Index head = head0;
    Index q_index = head * Index{256} + dim;
    loom::assume(loom::predicate::ge(q_index, 0) &&
                 loom::predicate::lt(q_index, Index{4096}));
    BFloat8 q_raw = loom::vector::load<BFloat8>(
        qview, loom::type::indices{tok, q_index});
    Float8 q_vec = loom::convert<Float8>(q_raw);
    int pos_word = loom::view::load(map, tok, Index{0});
    Index pos = loom::index::cast(pos_word);
    loom::assume(loom::predicate::range(pos, 0, 262143));
    loom::assume(loom::predicate::ge(pos, 0));
    loom::assume(loom::predicate::lt(pos, context));
    int row_word = loom::view::load(map, tok, Index{1});
    Index row = loom::index::cast(row_word);
    loom::assume(loom::predicate::range(row, 0, 1023));
    loom::assume(loom::predicate::lt(row, row_count));
    long long map_origin_word = loom::view::load(row_table, row, Index{4});
    long long map_origin_safe = map_origin_word;
    loom::assume(
        loom::predicate::range(map_origin_safe, 0, 9223372036854775807LL));
    Offset map_origin = loom::offset::cast(map_origin_safe);
    auto map_row = loom::buffer::view<loom::type::dynamic>(
        rows_i32, map_origin, loom::type::indices{blocks_per_row});
    Index count = pos + Index{1};
    Index page_count = (count + Index{63}) / Index{64};
    Index pages_per_split =
        (page_count + splits - Index{1}) / splits;
    Index begin = loom::index::min(split * pages_per_split, page_count);
    Index end = loom::index::min(begin + pages_per_split, page_count);
    Index kv_head_base = kv_head * Index{256};
    OnlineState state{neginf, 0.0f, z8};

    for (Index page_index = begin; page_index < end;
         page_index = page_index + Index{1}) {
      Index page_ok = page_index;
      loom::assume(loom::predicate::lt(page_ok, blocks_per_row));
      int page_word = loom::view::load(map_row, page_ok);
      Index page = loom::index::cast(page_word);
      loom::assume(loom::predicate::ge(page, 0));
      loom::assume(loom::predicate::lt(page, block_count));
      Index page_phys_base = page * Index{64};
      Index page_logical_base = page_index * Index{64};
      Index remaining = count - page_logical_base;
      Index keys_in_page = loom::index::min(remaining, Index{64});
      for (Index offset = Index{0}; offset < keys_in_page;
           offset = offset + Index{16}) {
        Index tile_remain = keys_in_page - offset;
        Index tile_count = loom::index::min(tile_remain, Index{16});
        [[loom::unroll]] for (Index iteration = Index{0}; iteration < Index{2};
                              iteration = iteration + Index{1}) {
          Index linear = iteration * Index{256} + thread;
          loom::assume(loom::predicate::range(linear, 0, 511));
          Index r0 = linear / Index{32};
          Index chunk0 = linear % Index{32};
          bool row_active = loom::index::ult(r0, tile_count);
          if (row_active) {
            Index r = r0;
            loom::assume(loom::predicate::lt(r, Index{16}));
            Index chunk = chunk0;
            loom::assume(loom::predicate::lt(chunk, Index{32}));
            Index channel = chunk * Index{8};
            loom::assume(loom::predicate::lt(channel, Index{256}));
            Index phys = page_phys_base + offset + r;
            loom::assume(loom::predicate::ge(phys, 0));
            loom::assume(loom::predicate::lt(phys, pool));
            Index k_idx = kv_head_base + channel;
            loom::assume(loom::predicate::ge(k_idx, 0));
            loom::assume(loom::predicate::lt(k_idx, Index{512}));
            Index v_idx = k_idx + Index{512};
            loom::assume(loom::predicate::ge(v_idx, 0));
            loom::assume(loom::predicate::lt(v_idx, Index{1024}));
            BFloat8 k_raw = loom::vector::load<BFloat8>(
                cache, loom::type::indices{phys, k_idx});
            loom::vector::store(k_raw, k_tile,
                                loom::type::indices{r, channel});
            BFloat8 v_raw = loom::vector::load<BFloat8>(
                cache, loom::type::indices{phys, v_idx});
            loom::vector::store(v_raw, v_tile,
                                loom::type::indices{r, channel});
          }
        }
        loom::kernel::workgroup::barrier();
        for (Index key_in_tile = Index{0}; key_in_tile < tile_count;
             key_in_tile = key_in_tile + Index{1}) {
          Index tile_row = key_in_tile;
          loom::assume(loom::predicate::lt(tile_row, Index{16}));
          BFloat8 k_stored = loom::vector::load<BFloat8>(
              k_tile, loom::type::indices{tile_row, dim});
          Float8 k_vec = loom::convert<Float8>(k_stored);
          BFloat8 v_stored = loom::vector::load<BFloat8>(
              v_tile, loom::type::indices{tile_row, dim});
          Float8 v_vec = loom::convert<Float8>(v_stored);
          state = qwen_online_update(q_vec, k_vec, v_vec, state);
        }
        loom::kernel::workgroup::barrier();
      }
    }
    Index slot = worker;
    loom::assume(loom::predicate::lt(slot, slots));
    loom::vector::store(state.acc, partial_view,
                        loom::type::indices{slot, warp, dim});
    if (lane == Index{0}) {
      loom::view::store(state.max_value, partial_view, slot, warp, Index{256});
      loom::view::store(state.sum_value, partial_view, slot, warp, Index{257});
    }
  }
}

static loom::kernel::configuration configure_attention_merge(
    Index active_tokens) {
  auto capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(active_tokens, 0, capacity));
  Index owners = active_tokens * Index{2};
  Index total = owners;
  loom::assume(loom::predicate::range(total, 0, 2147483647));
  Index workers = loom::index::max(total, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {256u, 1u, 1u}};
}

[[loom::kernel(configure_attention_merge),
  loom::symbol("qwen_coder_attention_merge")]]
void qwen_attention_merge(loom::type::buffer<int> epoch,
                          loom::type::buffer<const std::bfloat16_t> gate,
                          loom::type::buffer<std::bfloat16_t> output,
                          loom::type::buffer<unsigned char> partials)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  auto capacity = flash_next_token_count;
  Index slots = qwen_attention_partial_slots(capacity);
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index tokens = loom::index::cast(word);
  loom::assume(loom::predicate::range(tokens, 0, capacity));
  Index splits = qwen_attention_splits(tokens);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index owners = tokens * Index{2};
  bool active_worker = loom::index::ult(worker, owners);
  Index warp_raw = static_cast<Index>(loom::kernel::subgroup::id());
  loom::assume(loom::predicate::range(warp_raw, 0, 7));
  Index warp = warp_raw;
  Index lane_raw = static_cast<Index>(loom::kernel::subgroup::lane_id());
  loom::assume(loom::predicate::range(lane_raw, 0, 31));
  Index lane = lane_raw;
  Index dim = lane * Index{8};
  loom::assume(loom::predicate::lt(dim, Index{256}));

  auto gview = loom::buffer::view<loom::type::dynamic, 4096>(
      gate, loom::type::indices{capacity});
  auto oview = loom::buffer::view<loom::type::dynamic, 4096>(
      output, loom::type::indices{capacity});
  auto partial_floats = loom::buffer::cast<float>(partials);
  auto partial_view = loom::buffer::view<loom::type::dynamic, 8, 258>(
      partial_floats, loom::type::indices{slots});
  Float8 z8 = Float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float neginf = -loom::infinity();

  if (active_worker) {
    loom::assume(loom::predicate::range(worker, 0, owners));
    Index kv_head = worker % Index{2};
    loom::assume(loom::predicate::range(kv_head, 0, 1));
    Index tok = worker / Index{2};
    loom::assume(loom::predicate::ge(tok, 0) &&
                 loom::predicate::lt(tok, capacity));
    Index head0 = kv_head * Index{8} + warp;
    loom::assume(loom::predicate::ge(head0, 0) &&
                 loom::predicate::lt(head0, Index{16}));
    Index head = head0;
    Index q_index = head * Index{256} + dim;
    loom::assume(loom::predicate::ge(q_index, 0) &&
                 loom::predicate::lt(q_index, Index{4096}));
    Index slot_base = worker * splits;
    OnlineState state{neginf, 0.0f, z8};

    for (Index split = Index{0}; split < splits; split = split + Index{1}) {
      Index slot0 = slot_base + split;
      Index slot = slot0;
      loom::assume(loom::predicate::lt(slot, slots));
      float partial_sum = loom::view::load(partial_view, slot, warp, Index{257});
      bool nonzero = partial_sum > 0.0f;
      if (nonzero) {
        float partial_max =
            loom::view::load(partial_view, slot, warp, Index{256});
        Float8 partial_acc = loom::vector::load<Float8>(
            partial_view, loom::type::indices{slot, warp, dim});
        bool greater = partial_max > state.max_value;
        float newmax = greater ? partial_max : state.max_value;
        float old_diff = state.max_value - newmax;
        float old_scale = loom::scalar::approximate::expf(old_diff);
        float block_diff = partial_max - newmax;
        float block_scale = loom::scalar::approximate::expf(block_diff);
        float rescaled_sum = state.sum_value * old_scale;
        float scaled_sum = partial_sum * block_scale;
        float new_sum = rescaled_sum + scaled_sum;
        Float8 old_scale_vec = old_scale;
        Float8 block_scale_vec = block_scale;
        Float8 rescaled_acc = state.acc * old_scale_vec;
        Float8 scaled_acc = partial_acc * block_scale_vec;
        Float8 new_acc = rescaled_acc + scaled_acc;
        state = {newmax, new_sum, new_acc};
      }
    }
    Float8 sum_vec = state.sum_value;
    Float8 out_vec = state.acc / sum_vec;
    BFloat8 g_raw = loom::vector::load<BFloat8>(
        gview, loom::type::indices{tok, q_index});
    Float8 g_vec = loom::convert<Float8>(g_raw);
    Float8 gated = out_vec * g_vec;
    BFloat8 packed = loom::convert<BFloat8>(gated);
    loom::vector::store(packed, oview, loom::type::indices{tok, q_index});
  }
}

// --- Block-scaled INT8 paged KV publication -------------------------------

static loom::kernel::configuration configure_attn_kv_prepare_block8(
    Index active_tokens) {
  auto capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(active_tokens, 0, capacity));
  Index total = active_tokens * Index{2};
  Index capped = loom::index::min(total, Index{256});
  Index workers = loom::index::max(capped, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {256u, 1u, 1u}};
}

[[loom::kernel(configure_attn_kv_prepare_block8),
  loom::symbol("qwen_coder_attn_kv_prepare_block8")]]
void qwen_attn_kv_prepare_block8(
    loom::type::buffer<int> epoch,
    loom::type::buffer<const std::bfloat16_t> key_projection,
    loom::type::buffer<const std::bfloat16_t> value_projection,
    loom::type::buffer<const float> norm_weight,
    loom::type::buffer<unsigned char> state,
    loom::type::buffer<unsigned char> rows,
    loom::type::buffer<const int> mapping, Offset plane_origin) {
  auto capacity = flash_next_token_count;
  auto context = flash_next_context_capacity;
  auto pool = flash_next_pool_capacity;
  auto row_count = qwen_coder_rows;
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index tokens = loom::index::cast(word);
  loom::assume(loom::predicate::range(tokens, 0, capacity));
  Index total = tokens * Index{2};
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane_raw = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(lane_raw, 0, 255));
  Index lane = lane_raw;
  Index block_raw = static_cast<Index>(loom::kernel::subgroup::id());
  loom::assume(loom::predicate::range(block_raw, 0, 7));
  Index block = block_raw;
  Index sub_lane_raw = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index sub_lane = sub_lane_raw;

  auto kproj = loom::buffer::view<loom::type::dynamic, 512>(
      key_projection, loom::type::indices{capacity});
  auto vproj = loom::buffer::view<loom::type::dynamic, 512>(
      value_projection, loom::type::indices{capacity});
  auto weights = loom::buffer::view<256>(norm_weight, {});
  Index block_count = pool / Index{64};
  Index cache_bytes = block_count * Index{851968};
  Index cache_half = cache_bytes / Index{2};
  auto codes_i8 = loom::buffer::cast<signed char>(state);
  auto scales_bf = loom::buffer::cast<std::bfloat16_t>(state);
  auto codes = loom::buffer::view<loom::type::dynamic>(
      codes_i8, loom::type::indices{cache_bytes});
  auto scales = loom::buffer::view<loom::type::dynamic>(
      scales_bf, loom::type::indices{cache_half});
  auto rows_i64 = loom::buffer::cast<long long>(rows);
  auto rows_i32 = loom::buffer::cast<int>(rows);
  auto row_table = loom::buffer::view<loom::type::dynamic, 5>(
      rows_i64, loom::type::indices{row_count});
  auto map = loom::buffer::view<loom::type::dynamic, 4>(
      mapping, loom::type::indices{capacity});
  Index layer_offset = loom::index::cast(plane_origin);
  auto* scratch_shared = loom::buffer::alloca<float,
                                              loom::memory_space::workgroup,
                                              16>(256u);
  auto scratch = loom::buffer::view<256>(scratch_shared, {});
  Index blocks_per_row = context / Index{64};

  for (Index task = worker; task < total; task = task + workers) {
    Index current = task;
    loom::assume(loom::predicate::range(current, 0, total));
    Index tok = current / Index{2};
    Index head = current % Index{2};
    loom::assume(loom::predicate::ge(tok, 0) &&
                 loom::predicate::lt(tok, capacity));
    loom::assume(loom::predicate::ge(head, 0) &&
                 loom::predicate::lt(head, Index{2}));
    Index head_base = head * Index{256};
    Index k_index = head_base + lane;
    loom::assume(loom::predicate::ge(k_index, 0) &&
                 loom::predicate::lt(k_index, Index{512}));
    auto k_raw = loom::view::load(kproj, tok, k_index);
    auto v_raw = loom::view::load(vproj, tok, k_index);
    float kf = static_cast<float>(k_raw);
    int source_word = loom::view::load(map, tok, Index{3});
    float position = static_cast<float>(source_word);
    float weight = loom::view::load(weights, lane);
    float rotated = qwen_norm_rope(kf, weight, lane, position, scratch);
    int pos_word = loom::view::load(map, tok, Index{0});
    Index pos = loom::index::cast(pos_word);
    loom::assume(loom::predicate::range(pos, 0, 262143));
    loom::assume(loom::predicate::lt(pos, context));
    int row_word = loom::view::load(map, tok, Index{1});
    Index row = loom::index::cast(row_word);
    loom::assume(loom::predicate::ge(row, 0));
    loom::assume(loom::predicate::lt(row, row_count));
    long long map_origin_word = loom::view::load(row_table, row, Index{4});
    long long map_origin_safe = map_origin_word;
    loom::assume(
        loom::predicate::range(map_origin_safe, 0, 9223372036854775807LL));
    Offset map_origin = loom::offset::cast(map_origin_safe);
    auto map_row = loom::buffer::view<loom::type::dynamic>(
        rows_i32, map_origin, loom::type::indices{blocks_per_row});
    Index logical_block = pos / Index{64};
    loom::assume(loom::predicate::ge(logical_block, 0));
    loom::assume(loom::predicate::lt(logical_block, blocks_per_row));
    Index within = pos % Index{64};
    int page_word = loom::view::load(map_row, logical_block);
    Index page = loom::index::cast(page_word);
    loom::assume(loom::predicate::ge(page, 0));
    loom::assume(loom::predicate::lt(page, block_count));
    Index page_off = page * Index{851968};
    Index within_off = within * Index{1088};
    Index row_base0 = page_off + layer_offset;
    Index row_base1 = row_base0 + within_off;
    Index row_base = row_base1;
    loom::assume(loom::predicate::ge(row_base, 0));
    loom::assume(loom::predicate::lt(row_base, cache_bytes));
    Index k_code_pos = row_base + k_index;
    loom::assume(loom::predicate::ge(k_code_pos, 0));
    loom::assume(loom::predicate::lt(k_code_pos, cache_bytes));
    Index v_index = k_index + Index{512};
    loom::assume(loom::predicate::ge(v_index, 0));
    loom::assume(loom::predicate::lt(v_index, Index{1024}));
    Index v_code_pos = row_base + v_index;
    loom::assume(loom::predicate::ge(v_code_pos, 0));
    loom::assume(loom::predicate::lt(v_code_pos, cache_bytes));
    Index scale_byte = row_base + Index{1024};
    Index scale_half = scale_byte / Index{2};
    Index head_scales = head * Index{16};
    Index k_scale_idx = scale_half + head_scales + block;
    loom::assume(loom::predicate::ge(k_scale_idx, 0));
    loom::assume(loom::predicate::lt(k_scale_idx, cache_half));
    Index v_scale_base = head_scales + Index{8};
    Index v_scale_idx = scale_half + v_scale_base + block;
    loom::assume(loom::predicate::ge(v_scale_idx, 0));
    loom::assume(loom::predicate::lt(v_scale_idx, cache_half));

    auto k_packed = static_cast<std::bfloat16_t>(rotated);
    float k_ref = static_cast<float>(k_packed);
    float v_ref = static_cast<float>(v_raw);
    float k_abs = loom::scalar::absf(k_ref);
    float v_abs = loom::scalar::absf(v_ref);
    float k_max = loom::kernel::subgroup::reduce::maxnumf(k_abs);
    float v_max = loom::kernel::subgroup::reduce::maxnumf(v_abs);
    float k_scale_raw = k_max * 0.007874015748031496f;
    float v_scale_raw = v_max * 0.007874015748031496f;
    auto k_scale_bf = static_cast<std::bfloat16_t>(k_scale_raw);
    auto v_scale_bf = static_cast<std::bfloat16_t>(v_scale_raw);
    float k_scale = static_cast<float>(k_scale_bf);
    float v_scale = static_cast<float>(v_scale_bf);
    bool k_nz = k_scale > 0.0f;
    bool v_nz = v_scale > 0.0f;
    float k_safe = k_nz ? k_scale : 1.0f;
    float v_safe = v_nz ? v_scale : 1.0f;
    float k_scaled = k_ref / k_safe;
    float v_scaled = v_ref / v_safe;
    float k_clamped_hi = k_scaled > 127.0f ? 127.0f : k_scaled;
    float v_clamped_hi = v_scaled > 127.0f ? 127.0f : v_scaled;
    float k_clamped = k_clamped_hi < -127.0f ? -127.0f : k_clamped_hi;
    float v_clamped = v_clamped_hi < -127.0f ? -127.0f : v_clamped_hi;
    float k_rounded = loom::scalar::roundevenf(k_clamped);
    float v_rounded = loom::scalar::roundevenf(v_clamped);
    int k_i32 = static_cast<int>(k_rounded);
    int v_i32 = static_cast<int>(v_rounded);
    signed char k_code = static_cast<signed char>(k_i32);
    signed char v_code = static_cast<signed char>(v_i32);
    loom::view::store(k_code, codes, k_code_pos);
    loom::view::store(v_code, codes, v_code_pos);
    if (sub_lane == Index{0}) {
      loom::view::store(k_scale_bf, scales, k_scale_idx);
      loom::view::store(v_scale_bf, scales, v_scale_idx);
    }
    loom::kernel::workgroup::barrier();
  }
}

// --- Block-scaled INT8 paged attention partials ---------------------------

static loom::kernel::configuration configure_attention_partial_block8(
    Index active_tokens) {
  auto capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(active_tokens, 0, capacity));
  Index splits = qwen_attention_splits(active_tokens);
  Index owners = active_tokens * Index{2};
  Index total0 = owners * splits;
  Index total = total0;
  loom::assume(loom::predicate::range(total, 0, 2147483647));
  Index workers = loom::index::max(total, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {256u, 1u, 1u}};
}

[[loom::kernel(configure_attention_partial_block8),
  loom::symbol("qwen_coder_attention_partial_block8")]]
void qwen_attention_partial_block8(
    loom::type::buffer<int> epoch,
    loom::type::buffer<const std::bfloat16_t> query,
    loom::type::buffer<unsigned char> state,
    loom::type::buffer<unsigned char> rows,
    loom::type::buffer<const int> mapping, Offset plane_origin,
    loom::type::buffer<unsigned char> partials)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  auto capacity = flash_next_token_count;
  auto context = flash_next_context_capacity;
  auto pool = flash_next_pool_capacity;
  auto row_count = qwen_coder_rows;
  Index slots = qwen_attention_partial_slots(capacity);
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index tokens = loom::index::cast(word);
  loom::assume(loom::predicate::range(tokens, 0, capacity));
  Index splits = qwen_attention_splits(tokens);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index owners = tokens * Index{2};
  Index total = owners * splits;
  bool active_worker = loom::index::ult(worker, total);
  Index thread_raw = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(thread_raw, 0, 255));
  Index thread = thread_raw;
  Index warp_raw = static_cast<Index>(loom::kernel::subgroup::id());
  loom::assume(loom::predicate::range(warp_raw, 0, 7));
  Index warp = warp_raw;
  Index lane_raw = static_cast<Index>(loom::kernel::subgroup::lane_id());
  loom::assume(loom::predicate::range(lane_raw, 0, 31));
  Index lane = lane_raw;
  Index dim = lane * Index{8};
  loom::assume(loom::predicate::lt(dim, Index{256}));

  auto qview = loom::buffer::view<loom::type::dynamic, 4096>(
      query, loom::type::indices{capacity});
  Index block_count = pool / Index{64};
  Index cache_bytes = block_count * Index{851968};
  Index cache_half = cache_bytes / Index{2};
  auto codes_i8 = loom::buffer::cast<signed char>(state);
  auto scales_bf = loom::buffer::cast<std::bfloat16_t>(state);
  auto code_view = loom::buffer::view<loom::type::dynamic>(
      codes_i8, loom::type::indices{cache_bytes});
  auto scale_view = loom::buffer::view<loom::type::dynamic>(
      scales_bf, loom::type::indices{cache_half});
  Index layer_offset = loom::index::cast(plane_origin);
  auto rows_i64 = loom::buffer::cast<long long>(rows);
  auto rows_i32 = loom::buffer::cast<int>(rows);
  auto row_table = loom::buffer::view<loom::type::dynamic, 5>(
      rows_i64, loom::type::indices{row_count});
  auto map = loom::buffer::view<loom::type::dynamic, 4>(
      mapping, loom::type::indices{capacity});
  auto partial_floats = loom::buffer::cast<float>(partials);
  auto partial_view = loom::buffer::view<loom::type::dynamic, 8, 258>(
      partial_floats, loom::type::indices{slots});
  Index blocks_per_row = context / Index{64};
  auto* k_shared = loom::buffer::alloca<float,
                                          loom::memory_space::workgroup, 16>(
      4224u);
  auto* v_shared = loom::buffer::alloca<float,
                                          loom::memory_space::workgroup, 16>(
      4224u);
  auto k_tile = loom::buffer::view<16, 264>(k_shared, {});
  auto v_tile = loom::buffer::view<16, 264>(v_shared, {});
  Float8 z8 = Float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float neginf = -loom::infinity();

  if (active_worker) {
    loom::assume(loom::predicate::range(worker, 0, total));
    Index owner = worker / splits;
    Index split = worker % splits;
    loom::assume(loom::predicate::range(split, 0, 63));
    Index kv_head = owner % Index{2};
    loom::assume(loom::predicate::range(kv_head, 0, 1));
    Index tok = owner / Index{2};
    loom::assume(loom::predicate::ge(tok, 0) &&
                 loom::predicate::lt(tok, capacity));
    Index head0 = kv_head * Index{8} + warp;
    loom::assume(loom::predicate::ge(head0, 0) &&
                 loom::predicate::lt(head0, Index{16}));
    Index head = head0;
    Index q_index = head * Index{256} + dim;
    loom::assume(loom::predicate::ge(q_index, 0) &&
                 loom::predicate::lt(q_index, Index{4096}));
    BFloat8 q_raw = loom::vector::load<BFloat8>(
        qview, loom::type::indices{tok, q_index});
    Float8 q_vec = loom::convert<Float8>(q_raw);
    int pos_word = loom::view::load(map, tok, Index{0});
    Index pos = loom::index::cast(pos_word);
    loom::assume(loom::predicate::range(pos, 0, 262143));
    loom::assume(loom::predicate::ge(pos, 0));
    loom::assume(loom::predicate::lt(pos, context));
    int row_word = loom::view::load(map, tok, Index{1});
    Index row = loom::index::cast(row_word);
    loom::assume(loom::predicate::range(row, 0, 1023));
    loom::assume(loom::predicate::lt(row, row_count));
    long long map_origin_word = loom::view::load(row_table, row, Index{4});
    long long map_origin_safe = map_origin_word;
    loom::assume(
        loom::predicate::range(map_origin_safe, 0, 9223372036854775807LL));
    Offset map_origin = loom::offset::cast(map_origin_safe);
    auto map_row = loom::buffer::view<loom::type::dynamic>(
        rows_i32, map_origin, loom::type::indices{blocks_per_row});
    Index count = pos + Index{1};
    Index page_count = (count + Index{63}) / Index{64};
    Index pages_per_split = (page_count + splits - Index{1}) / splits;
    Index begin = loom::index::min(split * pages_per_split, page_count);
    Index end = loom::index::min(begin + pages_per_split, page_count);
    Index kv_head_base = kv_head * Index{256};
    Index kv_scale_base = kv_head * Index{16};
    OnlineState state{neginf, 0.0f, z8};

    for (Index page_index = begin; page_index < end;
         page_index = page_index + Index{1}) {
      Index page_ok = page_index;
      loom::assume(loom::predicate::lt(page_ok, blocks_per_row));
      int page_word = loom::view::load(map_row, page_ok);
      Index page = loom::index::cast(page_word);
      loom::assume(loom::predicate::ge(page, 0));
      loom::assume(loom::predicate::lt(page, block_count));
      Index page_phys_base = page * Index{851968};
      Index page_logical_base = page_index * Index{64};
      Index remaining = count - page_logical_base;
      Index keys_in_page = loom::index::min(remaining, Index{64});
      for (Index offset = Index{0}; offset < keys_in_page;
           offset = offset + Index{16}) {
        Index tile_remain = keys_in_page - offset;
        Index tile_count = loom::index::min(tile_remain, Index{16});
        [[loom::unroll]] for (Index iteration = Index{0}; iteration < Index{2};
                              iteration = iteration + Index{1}) {
          Index linear = iteration * Index{256} + thread;
          loom::assume(loom::predicate::range(linear, 0, 511));
          Index r0 = linear / Index{32};
          Index chunk0 = linear % Index{32};
          bool row_active = loom::index::ult(r0, tile_count);
          if (row_active) {
            Index r = r0;
            loom::assume(loom::predicate::lt(r, Index{16}));
            Index chunk = chunk0;
            loom::assume(loom::predicate::lt(chunk, Index{32}));
            Index channel = chunk * Index{8};
            loom::assume(loom::predicate::lt(channel, Index{256}));
            Index within = offset + r;
            Index within_off = within * Index{1088};
            Index row_base0 = page_phys_base + layer_offset;
            Index row_base1 = row_base0 + within_off;
            Index row_base = row_base1;
            loom::assume(loom::predicate::ge(row_base, 0));
            loom::assume(loom::predicate::lt(row_base, cache_bytes));
            Index k_col = kv_head_base + channel;
            loom::assume(loom::predicate::lt(k_col, Index{512}));
            Index k_code = row_base + k_col;
            Index cache_bytes_minus8 = cache_bytes - Index{8};
            loom::assume(loom::predicate::ge(k_code, 0));
            loom::assume(loom::predicate::le(k_code, cache_bytes_minus8));
            Index v_col = k_col + Index{512};
            loom::assume(loom::predicate::lt(v_col, Index{1024}));
            Index v_code = row_base + v_col;
            loom::assume(loom::predicate::ge(v_code, 0));
            loom::assume(loom::predicate::le(v_code, cache_bytes_minus8));
            Index scale_byte = row_base + Index{1024};
            Index scale_half = scale_byte / Index{2};
            Index block_col = channel / Index{32};
            Index k_scale_idx = scale_half + kv_scale_base + block_col;
            loom::assume(loom::predicate::lt(k_scale_idx, cache_half));
            Index v_scale_base = kv_scale_base + Index{8};
            Index v_scale_idx = scale_half + v_scale_base + block_col;
            loom::assume(loom::predicate::lt(v_scale_idx, cache_half));
            auto k_scale_b = loom::view::load(scale_view, k_scale_idx);
            auto v_scale_b = loom::view::load(scale_view, v_scale_idx);
            float k_scale_f = static_cast<float>(k_scale_b);
            float v_scale_f = static_cast<float>(v_scale_b);
            Int8Vector k_codes = loom::vector::load<Int8Vector>(
                code_view, loom::type::indices{k_code});
            Int8Vector v_codes = loom::vector::load<Int8Vector>(
                code_view, loom::type::indices{v_code});
            Float8 k_wide = loom::convert<Float8>(k_codes);
            Float8 v_wide = loom::convert<Float8>(v_codes);
            Float8 k_scale_vec = k_scale_f;
            Float8 v_scale_vec = v_scale_f;
            Float8 k_deq = k_wide * k_scale_vec;
            Float8 v_deq = v_wide * v_scale_vec;
            loom::vector::store(k_deq, k_tile,
                                loom::type::indices{r, channel});
            loom::vector::store(v_deq, v_tile,
                                loom::type::indices{r, channel});
          }
        }
        loom::kernel::workgroup::barrier();
        for (Index key_in_tile = Index{0}; key_in_tile < tile_count;
             key_in_tile = key_in_tile + Index{1}) {
          Index tile_row = key_in_tile;
          loom::assume(loom::predicate::lt(tile_row, Index{16}));
          Float8 k_vec = loom::vector::load<Float8>(
              k_tile, loom::type::indices{tile_row, dim});
          Float8 v_vec = loom::vector::load<Float8>(
              v_tile, loom::type::indices{tile_row, dim});
          state = qwen_online_update(q_vec, k_vec, v_vec, state);
        }
        loom::kernel::workgroup::barrier();
      }
    }
    Index slot = worker;
    loom::assume(loom::predicate::lt(slot, slots));
    loom::vector::store(state.acc, partial_view,
                        loom::type::indices{slot, warp, dim});
    if (lane == Index{0}) {
      loom::view::store(state.max_value, partial_view, slot, warp, Index{256});
      loom::view::store(state.sum_value, partial_view, slot, warp, Index{257});
    }
  }
}
