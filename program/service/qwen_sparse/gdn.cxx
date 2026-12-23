// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Gated delta-network convolution, recurrence, and output gating.
// Reader/writer origins address F32 state followed by three BF16 convolution
// rows; speculative execution publishes state only when the span contract
// permits it.

#include "../service.h"

#include "../../model/model_math.h"

#include <loomcxx/target.h>

using Float32 = float __attribute__((ext_vector_type(32)));
using BFloat32 = std::bfloat16_t __attribute__((ext_vector_type(32)));
using Matrix4 = loom::type::vector<loom::type::shape<4, 4>, float>;

struct GdnDimensions {
  Index value_heads;
  Index value_channels;
  Index qkv_channels;
  Index groups;
};

struct GdnGrid {
  Index tiles;
  Index workers;
};

struct GatedDeltaUpdateResult {
  Float32 next;
  float output;
};

LOOM_DEVICE LOOM_TEMPLATE_DECL("flash_next.gdn_convolve.body")
void gdn_convolve_apply(Index capacity, Index verification, Bytes span_arg,
                        Bytes origins_arg, Offset layer_origin, Bytes qkv_arg,
                        Bytes weight_arg, Bytes history_arg,
                        Bytes convolved_arg, Bytes norm_arg);

LOOM_TEMPLATE_DECL("gated_delta.update_128")
GatedDeltaUpdateResult gated_delta_update_128(Float32 prior, Float32 query,
                                              Float32 key, float value,
                                              float decay, float update_gate);

// Q and K each have 16 heads. One wave owns a 128-channel convolution
// vector and four waves share a workgroup.
[[loom::pure]] static LOOM_INLINE GdnDimensions gdn_dimensions() {
  QwenStack stack = qwen_stack();
  Index heads = stack.value_heads;
  Index qk_heads{32};
  Index width{128};
  Index waves{4};
  Index all_heads = heads + qk_heads;
  Index value_channels = heads * width;
  Index qkv_channels = all_heads * width;
  Index groups = all_heads / waves;
  return {heads, value_channels, qkv_channels, groups};
}

// A worker retains one state tile across each span it visits. Keep the
// plane of four tiles per head intact and round the four-groups-per-unit
// budget up to a complete plane. Neither the launch nor the traversal needs
// the product of the number of tiles and the number of live spans.
[[loom::pure]] static LOOM_INLINE GdnGrid gdn_grid(Index live, Index units) {
  QwenStack stack = qwen_stack();
  Index heads = stack.value_heads;
  Index columns_per_head{4};
  Index c1{1};
  Index tiles = heads * columns_per_head;
  Index rounding = heads - c1;
  Index rounded = units + rounding;
  Index planes = rounded / heads;
  Index workers = loom::index::min(live, planes);
  return {tiles, workers};
}

// Each wave owns 128 channels and carries three packed-input histories over
// the complete span. Only the final histories are published to global memory.
LOOM_TEMPLATE_DEF(gdn_convolve_apply)
LOOM_DEVICE void gdn_convolve_body(Index capacity, Index verification,
                                   Bytes span_arg, Bytes origins_arg,
                                   Offset layer_origin, Bytes qkv_arg,
                                   Bytes weight_arg, Bytes history_arg,
                                   Bytes convolved_arg, Bytes norm_arg) {
  Bytes span = loom::buffer::assume::noalias(span_arg);
  Bytes origins = loom::buffer::assume::noalias(origins_arg);
  Bytes qkv = loom::buffer::assume::noalias(qkv_arg);
  Bytes weight = loom::buffer::assume::noalias(weight_arg);
  Bytes history = loom::buffer::assume::noalias(history_arg);
  Bytes convolved = loom::buffer::assume::noalias(convolved_arg);
  Bytes norm = loom::buffer::assume::noalias(norm_arg);
  GdnDimensions dims = gdn_dimensions();
  Index value_heads = dims.value_heads;
  Index value_channels = dims.value_channels;
  Index qkv_channels = dims.qkv_channels;
  Index groups = dims.groups;
  (void)value_heads;
  (void)value_channels;
  (void)groups;
  Index first_span = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index span_stride = static_cast<Index>(loom::kernel::workgroup::count.y);
  Index span_count = read_epoch_span_count(span);
  for (Index span_index = first_span; span_index < span_count;
       span_index = span_index + span_stride) {
    loom::assume(loom::predicate::range(span_index, 0, span_count));
    SpanState state =
        load_span_state(span, origins, span_index, layer_origin, capacity);
    Index begin = state.begin;
    Index end = state.end;
    bool fresh = state.fresh;
    Offset reader = state.reader;
    Offset writer = state.writer;
    Offset origin{0};
    Index c0_index{0};
    Index c1{1};
    Index c2{2};
    Index c4{4};
    Index c32{32};
    Index width{128};
    Index group = static_cast<Index>(loom::kernel::workgroup::id.x);
    Index wave = static_cast<Index>(loom::kernel::subgroup::id());
    Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
    Index head = loom::index::madd(group, c4, wave);
    Index lane_channel = lane * c4;
    Index channel = loom::index::madd(head, width, lane_channel);
    auto qkv_bf16 = loom::buffer::cast<std::bfloat16_t>(qkv);
    auto weight_f32 = loom::buffer::cast<float>(weight);
    auto history_bf16 = loom::buffer::cast<std::bfloat16_t>(history);
    auto convolved_bf16 = loom::buffer::cast<std::bfloat16_t>(convolved);
    auto norm_f32 = loom::buffer::cast<float>(norm);
    auto input_view = loom::buffer::view<loom::type::dynamic,
                                         loom::type::dynamic>(
        qkv_bf16, origin, loom::type::indices{capacity, qkv_channels});
    auto weight_view = loom::buffer::view<loom::type::dynamic, 4>(
        weight_f32, origin, loom::type::indices{qkv_channels});
    auto history_view = loom::buffer::view<3, loom::type::dynamic>(
        history_bf16, reader, loom::type::indices{qkv_channels});
    auto write_history = loom::buffer::view<3, loom::type::dynamic>(
        history_bf16, writer, loom::type::indices{qkv_channels});
    auto output_view = loom::buffer::view<loom::type::dynamic,
                                          loom::type::dynamic>(
        convolved_bf16, origin, loom::type::indices{capacity, qkv_channels});
    auto norm_view = loom::buffer::view<loom::type::dynamic, 32>(
        norm_f32, origin, loom::type::indices{capacity});
    Matrix4 weights = loom::vector::load<Matrix4>(
        weight_view, loom::type::indices{channel, c0_index});
    Matrix4 taps = loom::vector::transpose<Matrix4, 1, 0>(weights);
    Float4 weight0 = loom::vector::extract<Float4, 0>(taps);
    Float4 weight1 = loom::vector::extract<Float4, 1>(taps);
    Float4 weight2 = loom::vector::extract<Float4, 2>(taps);
    Float4 weight3 = loom::vector::extract<Float4, 3>(taps);
    Float4 initial0 = Float4{0.0f, 0.0f, 0.0f, 0.0f};
    Float4 initial1 = initial0;
    Float4 initial2 = initial0;
    if (!fresh) {
      BFloat4 stored0 = loom::vector::load<BFloat4>(
          history_view, loom::type::indices{c0_index, channel});
      BFloat4 stored1 = loom::vector::load<BFloat4>(
          history_view, loom::type::indices{c1, channel});
      BFloat4 stored2 = loom::vector::load<BFloat4>(
          history_view, loom::type::indices{c2, channel});
      initial0 = loom::convert<Float4>(stored0);
      initial1 = loom::convert<Float4>(stored1);
      initial2 = loom::convert<Float4>(stored2);
    }
    float c0 = 0.0f;
    float epsilon = 9.9999999999999995e-07f;
    bool is_qk = loom::index::ult(head, c32);
    bool leader = lane == c0_index;
    Float4 history0 = initial0;
    Float4 history1 = initial1;
    Float4 history2 = initial2;
    for (Index token = begin; token < end; token = token + c1) {
      BFloat4 stored = loom::vector::load<BFloat4>(
          input_view, loom::type::indices{token, channel});
      Float4 current = loom::convert<Float4>(stored);
      Float4 product = history0 * weight0;
      Float4 sum1 = loom::vector::fmaf(history1, weight1, product);
      Float4 sum2 = loom::vector::fmaf(history2, weight2, sum1);
      Float4 sum = loom::vector::fmaf(current, weight3, sum2);
      Float4 activated = loom::vector::approximate::siluf(sum);
      BFloat4 packed = loom::convert<BFloat4>(activated);
      loom::vector::store(packed, output_view,
                          loom::type::indices{token, channel});
      if (is_qk) {
        Float4 published = loom::convert<Float4>(packed);
        Float4 squares = published * published;
        float partial = loom::vector::reduce::addf(squares, c0);
        float length_squared = loom::kernel::subgroup::reduce::addf(partial);
        if (leader) {
          float biased = length_squared + epsilon;
          float inverse = loom::scalar::approximate::rsqrtf(biased);
          loom::view::store(inverse, norm_view, token, head);
        }
      }
      history0 = history1;
      history1 = history2;
      history2 = current;
    }
    bool publish = span_publishes(verification, span, span_index);
    if (publish) {
      BFloat4 packed0 = loom::convert<BFloat4>(history0);
      BFloat4 packed1 = loom::convert<BFloat4>(history1);
      BFloat4 packed2 = loom::convert<BFloat4>(history2);
      loom::vector::store(packed0, write_history,
                          loom::type::indices{c0_index, channel});
      loom::vector::store(packed1, write_history,
                          loom::type::indices{c1, channel});
      loom::vector::store(packed2, write_history,
                          loom::type::indices{c2, channel});
    }
  }
}

static loom::kernel::configuration configure_gdn_convolve(Index active_spans) {
  GdnDimensions dims = gdn_dimensions();
  Index groups = dims.groups;
  Index threads{128};
  Index c1{1};
  Index spans = span_worker_count(active_spans);
  return {{loom::index::cast<unsigned>(groups),
           loom::index::cast<unsigned>(spans), 1u},
          {128u, 1u, 1u}};
}

[[loom::kernel(configure_gdn_convolve), loom::symbol("gdn_convolve")]]
void gdn_convolve(Index row_capacity, Bytes span_arg, Bytes origins_arg,
                  Offset layer_origin, Bytes qkv_arg, Bytes weight_arg,
                  Bytes history_arg, Bytes convolved_arg, Bytes norm_arg)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  loom::assume(loom::predicate::range(row_capacity, 1, 32768));
  Index capacity = row_capacity;
  Index verification = flash_next_verification_width;
  gdn_convolve_apply(capacity, verification, span_arg, origins_arg,
                     layer_origin, qkv_arg, weight_arg, history_arg,
                     convolved_arg, norm_arg);
}

static loom::kernel::configuration configure_gdn_convolve_commit() {
  GdnDimensions dims = gdn_dimensions();
  Index groups = dims.groups;
  Index threads{128};
  Index c1{1};
  Index span_capacity = flash_next_span_capacity;
  Index spans = span_worker_count(span_capacity);
  return {{loom::index::cast<unsigned>(groups),
           loom::index::cast<unsigned>(spans), 1u},
          {128u, 1u, 1u}};
}

[[loom::kernel(configure_gdn_convolve_commit),
  loom::symbol("gdn_convolve_commit")]]
void gdn_convolve_commit(Bytes span_arg, Bytes origins_arg,
                         Offset layer_origin, Bytes qkv_arg, Bytes weight_arg,
                         Bytes history_arg, Bytes convolved_arg, Bytes norm_arg)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  Index capacity = flash_next_token_count;
  Index verification{0};
  gdn_convolve_apply(capacity, verification, span_arg, origins_arg,
                     layer_origin, qkv_arg, weight_arg, history_arg,
                     convolved_arg, norm_arg);
}

// A persistent state repeatedly multiplies by decay. Native approximate exp
// loses the retained-state envelope near one; the five-FMA polynomial has
// truncation error below 9e-11 for |x| <= 1/16.
[[loom::inline, loom::symbol("flash_next_gdn_decay")]]
float gdn_decay(float log_decay) {
  float c1_f32 = 1.0f;
  float magnitude = loom::scalar::absf(log_decay);
  float radius = 0.0625f;
  bool near_zero = magnitude <= radius;
  float decay;
  if (near_zero) {
    float half = 0.5f;
    float sixth = 0.16666666666666666f;
    float twenty_fourth = 0.041666666666666664f;
    float one_hundred_twentieth = 0.0083333333333333332f;
    float p4 = loom::scalar::fmaf(log_decay, one_hundred_twentieth,
                                  twenty_fourth);
    float p3 = loom::scalar::fmaf(log_decay, p4, sixth);
    float p2 = loom::scalar::fmaf(log_decay, p3, half);
    float p1 = loom::scalar::fmaf(log_decay, p2, c1_f32);
    decay = loom::scalar::fmaf(log_decay, p1, c1_f32);
  } else {
    decay = loom::scalar::approximate::expf(log_decay);
  }
  return decay;
}

LOOM_DEVICE LOOM_TEMPLATE_DECL("flash_next.gdn_recur.body")
void gdn_recur_apply(Index capacity, Index verification, bool readout,
                     Bytes span_arg, Bytes origins_arg, Offset layer_origin,
                     Bytes qkv_arg, Bytes norm_arg, Bytes alpha_arg,
                     Bytes beta_arg, Bytes a_arg, Bytes bias_arg,
                     Bytes state_arg, Bytes output_arg);

// Each four-lane cluster carries one state column across the complete
// span, with 32 consecutive keys per lane. Preparation supplies -exp(A_log)
// in the checkpoint's V-head order. The checkpoint also selects the K head.
LOOM_TEMPLATE_DEF(gdn_recur_apply)
LOOM_DEVICE void gdn_recur_body(Index capacity, Index verification,
                                bool readout, Bytes span_arg,
                                Bytes origins_arg, Offset layer_origin,
                                Bytes qkv_arg, Bytes norm_arg, Bytes alpha_arg,
                                Bytes beta_arg, Bytes a_arg, Bytes bias_arg,
                                Bytes state_arg, Bytes output_arg) {
  Bytes span = loom::buffer::assume::noalias(span_arg);
  Bytes origins = loom::buffer::assume::noalias(origins_arg);
  Bytes qkv = loom::buffer::assume::noalias(qkv_arg);
  Bytes norm = loom::buffer::assume::noalias(norm_arg);
  Bytes alpha = loom::buffer::assume::noalias(alpha_arg);
  Bytes beta = loom::buffer::assume::noalias(beta_arg);
  Bytes a = loom::buffer::assume::noalias(a_arg);
  Bytes bias = loom::buffer::assume::noalias(bias_arg);
  Bytes state = loom::buffer::assume::noalias(state_arg);
  Bytes output = loom::buffer::assume::noalias(output_arg);
  GdnDimensions dims = gdn_dimensions();
  Index value_heads = dims.value_heads;
  Index value_channels = dims.value_channels;
  Index qkv_channels = dims.qkv_channels;
  Index groups = dims.groups;
  (void)groups;
  Index columns_per_head{4};
  Index within_span = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index first_span = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index span_stride = static_cast<Index>(loom::kernel::workgroup::count.y);
  Index span_count = read_epoch_span_count(span);
  for (Index span_index = first_span; span_index < span_count;
       span_index = span_index + span_stride) {
    loom::assume(loom::predicate::range(span_index, 0, span_count));
    Index head = within_span / columns_per_head;
    Index tile = within_span % columns_per_head;
    SpanState st =
        load_span_state(span, origins, span_index, layer_origin, capacity);
    Index begin = st.begin;
    Index end = st.end;
    bool fresh = st.fresh;
    Offset reader = st.reader;
    Offset writer = st.writer;
    Index c0_index{0};
    Index c1_index{1};
    Index c4{4};
    Index c16{16};
    Index keys_per_lane{32};
    Index width{128};
    Index key_origin{2048};
    Index value_origin{4096};
    Offset origin{0};
    auto qkv_bf16 = loom::buffer::cast<std::bfloat16_t>(qkv);
    auto norm_f32 = loom::buffer::cast<float>(norm);
    auto alpha_f32 = loom::buffer::cast<float>(alpha);
    auto beta_f32 = loom::buffer::cast<float>(beta);
    auto a_f32 = loom::buffer::cast<float>(a);
    auto bias_f32 = loom::buffer::cast<float>(bias);
    auto state_f32 = loom::buffer::cast<float>(state);
    auto output_bf16 = loom::buffer::cast<std::bfloat16_t>(output);
    auto qkv_view = loom::buffer::view<loom::type::dynamic,
                                       loom::type::dynamic>(
        qkv_bf16, origin, loom::type::indices{capacity, qkv_channels});
    auto norm_view = loom::buffer::view<loom::type::dynamic, 32>(
        norm_f32, origin, loom::type::indices{capacity});
    auto alpha_view = loom::buffer::view<loom::type::dynamic,
                                         loom::type::dynamic>(
        alpha_f32, origin, loom::type::indices{capacity, value_heads});
    auto beta_view = loom::buffer::view<loom::type::dynamic,
                                        loom::type::dynamic>(
        beta_f32, origin, loom::type::indices{capacity, value_heads});
    auto a_view = loom::buffer::view<loom::type::dynamic>(
        a_f32, origin, loom::type::indices{value_heads});
    auto bias_view = loom::buffer::view<loom::type::dynamic>(
        bias_f32, origin, loom::type::indices{value_heads});
    auto state_view = loom::buffer::view<loom::type::dynamic, 128, 128>(
        state_f32, reader, loom::type::indices{value_heads});
    auto write_state = loom::buffer::view<loom::type::dynamic, 128, 128>(
        state_f32, writer, loom::type::indices{value_heads});
    Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
    Index lane = thread % c4;
    Index local_column = thread / c4;
    Index tile_column = tile * keys_per_lane;
    Index column = tile_column + local_column;
    Index key_begin = lane * keys_per_lane;
    Index key_head = qwen_key_head(head);
    Index key_norm_index = key_head + c16;
    Index query_channel = loom::index::madd(key_head, width, key_begin);
    Index key_channel = query_channel + key_origin;
    Index value_column = loom::index::madd(head, width, column);
    Index value_channel = value_column + value_origin;
    Float32 initial = Float32{};
    if (!fresh) {
      initial = loom::vector::load<Float32>(
          state_view, loom::type::indices{head, column, key_begin});
    } else {
      Float32 zero = Float32{};
      initial = zero;
    }
    float stored_a = loom::view::load(a_view, head);
    float stored_bias = loom::view::load(bias_view, head);
    float query_factor = 0.088388347648318447f;
    float c1 = 1.0f;
    bool leader = lane == c0_index;
    Float32 old = initial;
    for (Index token = begin; token < end; token = token + c1_index) {
      BFloat32 packed_query = loom::vector::load<BFloat32>(
          qkv_view, loom::type::indices{token, query_channel});
      BFloat32 packed_key = loom::vector::load<BFloat32>(
          qkv_view, loom::type::indices{token, key_channel});
      Float32 query_values = loom::convert<Float32>(packed_query);
      Float32 key_values = loom::convert<Float32>(packed_key);
      float query_inverse = loom::view::load(norm_view, token, key_head);
      float key_inverse = loom::view::load(norm_view, token, key_norm_index);
      float query_scale = query_inverse * query_factor;
      Float32 query_scales = query_scale;
      Float32 key_scales = key_inverse;
      Float32 query_rows = query_values * query_scales;
      Float32 key_rows = key_values * key_scales;
      float alpha_value = loom::view::load(alpha_view, token, head);
      float biased = alpha_value + stored_bias;
      float positive = loom::scalar::approximate::softplusf(biased);
      float log_decay = positive * stored_a;
      float decay = gdn_decay(log_decay);
      std::bfloat16_t packed_value =
          loom::view::load(qkv_view, token, value_channel);
      float value = static_cast<float>(packed_value);
      float beta_value = loom::view::load(beta_view, token, head);
      float negative_beta = -beta_value;
      float beta_exp = loom::scalar::approximate::expf(negative_beta);
      float beta_denominator = c1 + beta_exp;
      float beta_gate = c1 / beta_denominator;
      GatedDeltaUpdateResult update =
          gated_delta_update_128(old, query_rows, key_rows, value, decay,
                                 beta_gate);
      Float32 next = update.next;
      float output_value = update.output;
      bool writes = leader && readout;
      if (writes) {
        auto output_view = loom::buffer::view<loom::type::dynamic,
                                              loom::type::dynamic>(
            output_bf16, origin, loom::type::indices{capacity, value_channels});
        std::bfloat16_t packed_output =
            static_cast<std::bfloat16_t>(output_value);
        loom::view::store(packed_output, output_view, token, value_column);
      }
      old = next;
    }
    bool publish = span_publishes(verification, span, span_index);
    if (publish) {
      loom::vector::store(old, write_state,
                          loom::type::indices{head, column, key_begin});
    }
  }
}

static loom::kernel::configuration configure_gdn_recur(Index span_count) {
  Index units = loom::target::execution::unit_count();
  Index lanes{128};
  Index c1{1};
  GdnGrid grid = gdn_grid(span_count, units);
  return {{loom::index::cast<unsigned>(grid.tiles),
           loom::index::cast<unsigned>(grid.workers), 1u},
          {128u, 1u, 1u}};
}

[[loom::kernel(configure_gdn_recur), loom::symbol("gdn_recur")]]
void gdn_recur(Bytes span_arg, Bytes origins_arg, Offset layer_origin,
               Bytes qkv_arg, Bytes norm_arg, Bytes alpha_arg, Bytes beta_arg,
               Bytes a_arg, Bytes bias_arg, Bytes state_arg, Bytes output_arg)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  Index capacity = flash_next_token_count;
  Index verification = flash_next_verification_width;
  bool readout = true;
  gdn_recur_apply(capacity, verification, readout, span_arg, origins_arg,
                  layer_origin, qkv_arg, norm_arg, alpha_arg, beta_arg, a_arg,
                  bias_arg, state_arg, output_arg);
}

static loom::kernel::configuration configure_gdn_recur_commit() {
  Index units = loom::target::execution::unit_count();
  Index span_capacity = flash_next_span_capacity;
  GdnGrid grid = gdn_grid(span_capacity, units);
  return {{loom::index::cast<unsigned>(grid.tiles),
           loom::index::cast<unsigned>(grid.workers), 1u},
          {128u, 1u, 1u}};
}

[[loom::kernel(configure_gdn_recur_commit),
  loom::symbol("gdn_recur_commit")]]
void gdn_recur_commit(Bytes span_arg, Bytes origins_arg, Offset layer_origin,
                      Bytes qkv_arg, Bytes norm_arg, Bytes alpha_arg,
                      Bytes beta_arg, Bytes a_arg, Bytes bias_arg,
                      Bytes state_arg)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  Index capacity = flash_next_token_count;
  Index verification{0};
  Bytes unused = loom::buffer::null<unsigned char>();
  bool readout = false;
  gdn_recur_apply(capacity, verification, readout, span_arg, origins_arg,
                  layer_origin, qkv_arg, norm_arg, alpha_arg, beta_arg, a_arg,
                  bias_arg, state_arg, unused);
}

// Normalization and the model's sigmoid gate share the final BF16 publication.
// A workgroup visits a contiguous 256-token panel, with independent waves
// owning rows. Paneling bounds the launch and keeps neighboring heads on the
// same input region without changing the per-row subgroup reduction.
static loom::kernel::configuration configure_gdn_gate(Index live_rows) {
  QwenStack stack = qwen_stack();
  Index heads = stack.value_heads;
  Index tokens = flash_next_token_count;
  Index wave_size{32};
  Index c1{1};
  Index c8{8};
  bool large = loom::index::uge(tokens, c8);
  Index waves = large ? c8 : c1;
  Index panel_rows{256};
  Index rounding = panel_rows - c1;
  Index rounded = live_rows + rounding;
  Index workers = rounded / panel_rows;
  Index threads = waves * wave_size;
  return {{loom::index::cast<unsigned>(heads),
           loom::index::cast<unsigned>(workers), 1u},
          {loom::index::cast<unsigned>(threads), 1u, 1u}};
}

[[loom::kernel(configure_gdn_gate), loom::symbol("gdn_gate")]]
void gdn_gate(Bytes span_arg, Bytes raw_arg, Bytes z_arg, Bytes weight_arg,
              Bytes output_arg)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  Bytes span = loom::buffer::assume::noalias(span_arg);
  Bytes raw = loom::buffer::assume::noalias(raw_arg);
  Bytes z = loom::buffer::assume::noalias(z_arg);
  Bytes weight = loom::buffer::assume::noalias(weight_arg);
  Bytes output = loom::buffer::assume::noalias(output_arg);
  GdnDimensions dims = gdn_dimensions();
  Index value_heads = dims.value_heads;
  Index value_channels = dims.value_channels;
  Index qkv_channels = dims.qkv_channels;
  Index groups = dims.groups;
  (void)value_heads;
  (void)qkv_channels;
  (void)groups;
  Index capacity = flash_next_token_count;
  Index end = read_epoch_token_count(span, capacity);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index wave = static_cast<Index>(loom::kernel::subgroup::id());
  Index waves = static_cast<Index>(loom::kernel::subgroup::count());
  Index panel_rows{256};
  Index panel_begin = worker * panel_rows;
  Index panel_limit = panel_begin + panel_rows;
  Index panel_end = loom::index::min(end, panel_limit);
  Index first = panel_begin + wave;
  auto raw_bf16 = loom::buffer::cast<std::bfloat16_t>(raw);
  auto z_bf16 = loom::buffer::cast<std::bfloat16_t>(z);
  auto weight_f32 = loom::buffer::cast<float>(weight);
  auto output_bf16 = loom::buffer::cast<std::bfloat16_t>(output);
  for (Index token = first; token < panel_end; token = token + waves) {
    loom::assume(loom::predicate::range(token, 0, capacity));
    Index head = static_cast<Index>(loom::kernel::workgroup::id.x);
    Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
    Index c4{4};
    Index width{128};
    Offset origin{0};
    Index component = lane * c4;
    Index channel = loom::index::madd(head, width, component);
    auto raw_view = loom::buffer::view<loom::type::dynamic,
                                       loom::type::dynamic>(
        raw_bf16, origin, loom::type::indices{capacity, value_channels});
    auto z_view = loom::buffer::view<loom::type::dynamic,
                                     loom::type::dynamic>(
        z_bf16, origin, loom::type::indices{capacity, value_channels});
    auto weight_view = loom::buffer::view<128>(weight_f32, origin, {});
    auto output_view = loom::buffer::view<loom::type::dynamic,
                                          loom::type::dynamic>(
        output_bf16, origin, loom::type::indices{capacity, value_channels});
    BFloat4 packed_raw = loom::vector::load<BFloat4>(
        raw_view, loom::type::indices{token, channel});
    BFloat4 packed_z = loom::vector::load<BFloat4>(
        z_view, loom::type::indices{token, channel});
    Float4 values = loom::convert<Float4>(packed_raw);
    Float4 z_values = loom::convert<Float4>(packed_z);
    Float4 weights = loom::vector::load<Float4>(
        weight_view, loom::type::indices{component});
    float c0 = 0.0f;
    float one_over_width = 0.0078125f;
    float epsilon = 9.9999999999999995e-07f;
    Float4 squares = values * values;
    float partial = loom::vector::reduce::addf(squares, c0);
    float sum = loom::kernel::subgroup::reduce::addf(partial);
    float mean = sum * one_over_width;
    float biased = mean + epsilon;
    float inverse = loom::scalar::approximate::rsqrtf(biased);
    Float4 inverses = inverse;
    Float4 unit = values * inverses;
    BFloat4 unit_packed = loom::convert<BFloat4>(unit);
    Float4 unit_rounded = loom::convert<Float4>(unit_packed);
    Float4 scaled = unit_rounded * weights;
    Float4 negative = -z_values;
    Float4 exponential = loom::vector::approximate::expf(negative);
    Float4 c1v = Float4{1.0f, 1.0f, 1.0f, 1.0f};
    Float4 denominator = c1v + exponential;
    Float4 sigmoid = c1v / denominator;
    Float4 silu = z_values * sigmoid;
    Float4 gated = scaled * silu;
    BFloat4 packed = loom::convert<BFloat4>(gated);
    loom::vector::store(packed, output_view,
                        loom::type::indices{token, channel});
  }
}

// Fused GDN normalization, output gate, and 128-channel E4M3FN quantization.
// Each subgroup owns one 128-channel head block, which is also one quantize
// block, so the gated BF16 row never round-trips through global memory.
static loom::kernel::configuration configure_gdn_gate_quantize(Index live_rows) {
  QwenStack stack = qwen_stack();
  Index heads = stack.value_heads;
  Index capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(live_rows, 0, capacity));
  Index live = live_rows;
  Index c1{1};
  Index c8{8};
  Index wave_size{32};
  Index panel_rows{256};
  Index rounding = panel_rows - c1;
  Index rounded = live + rounding;
  Index panels0 = rounded / panel_rows;
  Index panels = loom::index::max(panels0, c1);
  bool large = loom::index::uge(capacity, c8);
  Index waves = large ? c8 : c1;
  Index threads = waves * wave_size;
  return {{loom::index::cast<unsigned>(heads),
           loom::index::cast<unsigned>(panels), 1u},
          {loom::index::cast<unsigned>(threads), 1u, 1u}};
}

[[loom::kernel(configure_gdn_gate_quantize),
  loom::symbol("qwen_coder_gdn_gate_quantize")]]
void qwen_gdn_gate_quantize(Bytes epoch, Bytes raw_arg, Bytes z_arg,
                            Bytes weight_arg, Bytes codes_arg,
                            Bytes scales_arg)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  Bytes raw = loom::buffer::assume::noalias(raw_arg);
  Bytes z = loom::buffer::assume::noalias(z_arg);
  Bytes weight = loom::buffer::assume::noalias(weight_arg);
  Bytes codes = loom::buffer::assume::noalias(codes_arg);
  Bytes scales = loom::buffer::assume::noalias(scales_arg);
  GdnDimensions dims = gdn_dimensions();
  Index value_heads = dims.value_heads;
  Index value_channels = dims.value_channels;
  Index qkv_channels = dims.qkv_channels;
  Index groups = dims.groups;
  (void)value_channels;
  (void)qkv_channels;
  (void)groups;
  Index capacity = flash_next_token_count;
  Index end = read_epoch_token_count(epoch, capacity);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index wave = static_cast<Index>(loom::kernel::subgroup::id());
  Index waves = static_cast<Index>(loom::kernel::subgroup::count());
  Index panel_rows{256};
  Index panel_begin = worker * panel_rows;
  Index panel_limit = panel_begin + panel_rows;
  Index panel_end = loom::index::min(end, panel_limit);
  Index first = panel_begin + wave;
  Index head = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Offset origin{0};
  Index c0i{0};
  Index c4{4};
  Index width{128};
  Index component = lane * c4;
  Index channel = loom::index::madd(head, width, component);
  auto raw_bf16 = loom::buffer::cast<std::bfloat16_t>(raw);
  auto z_bf16 = loom::buffer::cast<std::bfloat16_t>(z);
  auto weight_f32 = loom::buffer::cast<float>(weight);
  auto code_f8 = loom::buffer::cast<loom::type::float8_e4m3fn_t>(codes);
  auto scale_f32 = loom::buffer::cast<float>(scales);
  auto raw_view = loom::buffer::view<loom::type::dynamic,
                                     loom::type::dynamic>(
      raw_bf16, origin, loom::type::indices{capacity, value_channels});
  auto z_view = loom::buffer::view<loom::type::dynamic,
                                   loom::type::dynamic>(
      z_bf16, origin, loom::type::indices{capacity, value_channels});
  auto weights_view = loom::buffer::view<128>(weight_f32, origin, {});
  auto code_view = loom::buffer::view<loom::type::dynamic, 4096>(
      code_f8, origin, loom::type::indices{capacity});
  auto scale_view = loom::buffer::view<loom::type::dynamic, 32>(
      scale_f32, origin, loom::type::indices{capacity});
  Float4 weights = loom::vector::load<Float4>(
      weights_view, loom::type::indices{component});
  float c0 = 0.0f;
  float one_over_width = 0.0078125f;
  float epsilon = 9.9999999999999995e-07f;
  float q_epsilon = 9.9999999999999995e-11f;
  float inv448 = 0.002232142857142857f;
  Float4 hi = Float4{448.0f, 448.0f, 448.0f, 448.0f};
  Float4 lo = Float4{-448.0f, -448.0f, -448.0f, -448.0f};
  float zero = 0.0f;
  for (Index token = first; token < panel_end; token = token + waves) {
    loom::assume(loom::predicate::range(token, 0, capacity));
    BFloat4 packed_raw = loom::vector::load<BFloat4>(
        raw_view, loom::type::indices{token, channel});
    BFloat4 packed_z = loom::vector::load<BFloat4>(
        z_view, loom::type::indices{token, channel});
    Float4 values = loom::convert<Float4>(packed_raw);
    Float4 z_values = loom::convert<Float4>(packed_z);
    Float4 squares = values * values;
    float partial = loom::vector::reduce::addf(squares, c0);
    float sum = loom::kernel::subgroup::reduce::addf(partial);
    float mean = sum * one_over_width;
    float biased = mean + epsilon;
    float inverse = loom::scalar::approximate::rsqrtf(biased);
    Float4 inverses = inverse;
    Float4 unit = values * inverses;
    BFloat4 unit_packed = loom::convert<BFloat4>(unit);
    Float4 unit_rounded = loom::convert<Float4>(unit_packed);
    Float4 scaled = unit_rounded * weights;
    Float4 negative = -z_values;
    Float4 exponential = loom::vector::approximate::expf(negative);
    Float4 c1v = Float4{1.0f, 1.0f, 1.0f, 1.0f};
    Float4 denominator = c1v + exponential;
    Float4 sigmoid = c1v / denominator;
    Float4 silu = z_values * sigmoid;
    Float4 gated = scaled * silu;
    BFloat4 packed = loom::convert<BFloat4>(gated);
    Float4 rounded = loom::convert<Float4>(packed);
    Float4 absolute = loom::vector::absf(rounded);
    float local_max = loom::vector::reduce::maxnumf(absolute, zero);
    float maximum = loom::kernel::subgroup::reduce::maxnumf(local_max);
    bool positive = maximum > q_epsilon;
    float absmax = positive ? maximum : q_epsilon;
    float qscale = absmax * inv448;
    Float4 qscalev = qscale;
    Float4 qscaled = rounded / qscalev;
    Mask4 above = loom::vector::cmpf::ogt<Mask4>(qscaled, hi);
    Float4 clamped_hi = loom::vector::select(above, hi, qscaled);
    Mask4 below = loom::vector::cmpf::olt<Mask4>(qscaled, lo);
    Float4 clamped = loom::vector::select(below, lo, clamped_hi);
    F8x4 codes_vec = loom::convert<F8x4>(clamped);
    loom::vector::store(codes_vec, code_view,
                        loom::type::indices{token, channel});
    bool leader = lane == c0i;
    if (leader) {
      loom::view::store(qscale, scale_view, token, head);
    }
  }
}
