// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Joint routed/shared projection and stable top-k expert selection. F32
// probabilities preserve lower-ID tie ordering before expert-owned tasks
// consume them.

#include "../service.h"

#include "../../model/model_math.h"

#include <loomcxx/target.h>

// Original BF16 parameters contract the same packed BF16 activation used by
// both the routed and shared expert branches. The checkpoint router and
// shared-expert gate are BF16 tensors, so keep them in their native format
// instead of widening them to F32 during preparation.
static LOOM_INLINE float route_partial(Index token0, Index row0, Index rows,
                                       Index lane0, Bytes input, Bytes weight) {
  Index tokens = flash_next_token_count;
  loom::assume(loom::predicate::ge(row0, 0) &&
               loom::predicate::lt(row0, rows));
  Index row = row0;
  loom::assume(loom::predicate::ge(token0, 0) &&
               loom::predicate::lt(token0, tokens));
  Index token = token0;
  loom::assume(loom::predicate::range(lane0, 0, 31));
  Index lane = lane0;
  Offset origin{0};
  Index c0_index{0};
  Index c1{1};
  Index c8{8};
  Index stride{256};
  QwenDimensions dims = qwen_dimensions();
  Index width = dims.hidden;
  Index heads = dims.query_heads;
  (void)heads;
  Index blocks = width / stride;
  Index depth{2};
  (void)depth;
  Index lane_begin = lane * c8;
  auto input_bf16 = loom::buffer::cast<std::bfloat16_t>(input);
  auto weight_bf16 = loom::buffer::cast<std::bfloat16_t>(weight);
  auto input_view = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input_bf16, origin, loom::type::indices{tokens, width});
  auto weight_view =
      loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
          weight_bf16, origin, loom::type::indices{rows, width});
  Float8 partial = Float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  int blocks_i = loom::index::cast<int>(blocks);
  [[loom::pipeline(2)]] for (int block = 0; block < blocks_i; ++block) {
    Index block_index = loom::index::cast(block);
    Index channel = loom::index::madd(block_index, stride, lane_begin);
    BFloat8 stored = loom::vector::load<BFloat8>(
        input_view, loom::type::indices{token, channel});
    Float8 values = loom::convert<Float8>(stored);
    BFloat8 weights_bf16 = loom::vector::load<BFloat8>(
        weight_view, loom::type::indices{row, channel});
    Float8 weights = loom::convert<Float8>(weights_bf16);
    partial = loom::vector::fmaf(values, weights, partial);
  }
  float sum = loom::vector::reduce::addf(partial, 0.0f);
  return sum;
}

// A workgroup stages one complete BF16 coefficient row, then strides over
// four-token cohorts. Larger prompts reuse the row without a larger grid,
// more accumulators, or a different reduction order. Each wave owns a token.
static LOOM_INLINE void route_shared_row(Bytes span, Bytes input,
                                         Bytes route_weight, Bytes shared_weight,
                                         Bytes logits, Bytes gate) {
  Index tokens = flash_next_token_count;
  Index end = read_epoch_token_count(span, tokens);
  auto column_raw = static_cast<Index>(loom::kernel::workgroup::id.x);
  auto cohort_raw = static_cast<Index>(loom::kernel::workgroup::id.y);
  auto thread_raw = static_cast<Index>(loom::kernel::workitem::id.x);
  auto wave_raw = static_cast<Index>(loom::kernel::subgroup::id());
  auto lane_raw = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index column = column_raw;
  Index cohort = cohort_raw;
  Index thread = thread_raw;
  Index wave = wave_raw;
  Index lane = lane_raw;
  Index c0_index{0};
  Index c1_index{1};
  Index c4_index{4};
  Index c8_index{8};
  QwenExperts experts = qwen_experts();
  Index route_rows = experts.experts;
  Index selected = experts.routes;
  Index channels = experts.channels;
  (void)selected;
  (void)channels;
  QwenDimensions dims = qwen_dimensions();
  Index width = dims.hidden;
  Index heads = dims.query_heads;
  (void)heads;
  Index load_stride{1024};
  Offset word{2};
  Offset row_bytes = loom::index::scale(width, word);
  Index first = cohort * c4_index;
  bool active_cohort = loom::index::ult(first, end);
  if (active_cohort) {
    bool is_route = loom::index::ult(column, route_rows);
    Index row = is_route ? column : c0_index;
    Bytes weight = is_route ? route_weight : shared_weight;
    Offset row_origin = loom::index::scale(row, row_bytes);
    auto weight_bf16 = loom::buffer::cast<std::bfloat16_t>(weight);
    auto weights = loom::buffer::view<loom::type::dynamic>(
        weight_bf16, row_origin, loom::type::indices{width});
    Offset origin{0};
    auto* resident_ptr = loom::buffer::alloca<loom::memory_space::workgroup, 16>(
        row_bytes);
    Bytes resident = loom::buffer::root(resident_ptr);
    auto resident_bf16 = loom::buffer::cast<std::bfloat16_t>(resident);
    auto tile = loom::buffer::view<loom::type::dynamic>(
        resident_bf16, origin, loom::type::indices{width});
    Index begin = thread * c8_index;
    for (Index channel = begin; channel < width; channel = channel + load_stride) {
      loom::assume(loom::predicate::range(channel, 0, width));
      BFloat8 values = loom::vector::load<BFloat8>(
          weights, loom::type::indices{channel});
      loom::vector::store(values, tile, loom::type::indices{channel});
    }
    // Inactive token waves also load coefficients consumed by the live waves.
    loom::kernel::barrier<loom::memory_space::workgroup,
                          loom::atomic::scope::workgroup,
                          loom::atomic::ordering::acq_rel>();
    Index cohorts =
        static_cast<Index>(loom::kernel::workgroup::count.y);
    Index stride = cohorts * c4_index;
    for (Index base = first; base < end; base = base + stride) {
      loom::assume(loom::predicate::ge(base, 0));
      Index token = base + wave;
      bool live = loom::index::ult(token, end);
      if (live) {
        loom::assume(loom::predicate::ge(token, 0) &&
                     loom::predicate::lt(token, end));
        float partial =
            route_partial(token, c0_index, c1_index, lane, input, resident);
        float sum = loom::kernel::subgroup::reduce::addf(partial);
        bool leader = lane == c0_index;
        if (leader) {
          if (is_route) {
            loom::assume(loom::predicate::lt(column, route_rows));
            Index bounded_column = column;
            auto logits_f32 = loom::buffer::cast<float>(logits);
            auto output = loom::buffer::view<loom::type::dynamic,
                                             loom::type::dynamic>(
                logits_f32, origin, loom::type::indices{tokens, route_rows});
            loom::view::store(sum, output, token, bounded_column);
          } else {
            float unit = 1.0f;
            float negative = -sum;
            float exponential = loom::scalar::approximate::expf(negative);
            float denominator = unit + exponential;
            float sigmoid = unit / denominator;
            auto gate_f32 = loom::buffer::cast<float>(gate);
            auto output = loom::buffer::view<loom::type::dynamic>(
                gate_f32, origin, loom::type::indices{tokens});
            loom::view::store(sigmoid, output, token);
          }
        }
      }
    }
  }
}

// One wave per output row for a single token. Additional tokens share each
// coefficient load across four waves in the grouped projection.
static loom::kernel::configuration configure_route_project_single(
    Index active_rows) {
  QwenExperts experts = qwen_experts();
  Index experts_n = experts.experts;
  Index rows_per_group{4};
  Index c1{1};
  Index regular = experts_n / rows_per_group;
  Index rows = regular + c1;
  return {{loom::index::cast<unsigned>(rows),
           loom::index::cast<unsigned>(active_rows), 1u},
          {128u, 1u, 1u}};
}

[[loom::kernel(configure_route_project_single),
  loom::symbol("route_project_single")]]
void route_project_single(Bytes span_arg, Bytes input_arg,
                          Bytes route_weight_arg, Bytes shared_weight_arg,
                          Bytes logits_arg, Bytes gate_arg)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  Bytes span = loom::buffer::assume::noalias(span_arg);
  Bytes input = loom::buffer::assume::noalias(input_arg);
  Bytes route_weight = loom::buffer::assume::noalias(route_weight_arg);
  Bytes shared_weight = loom::buffer::assume::noalias(shared_weight_arg);
  Bytes logits = loom::buffer::assume::noalias(logits_arg);
  Bytes gate = loom::buffer::assume::noalias(gate_arg);
  Index tokens = flash_next_token_count;
  Index end = read_epoch_token_count(span, tokens);
  Index token = static_cast<Index>(loom::kernel::workgroup::id.y);
  Index group = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index wave = static_cast<Index>(loom::kernel::subgroup::id());
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index c4{4};
  QwenExperts experts = qwen_experts();
  Index rows = experts.experts;
  Index extra{1};
  Index last = rows + extra;
  Index row = loom::index::madd(group, c4, wave);
  bool active_token = loom::index::ult(token, end);
  bool valid_row = loom::index::ult(row, last);
  bool active = active_token && valid_row;
  if (active) {
    Index c0_index{0};
    Index c1_index{1};
    bool is_route = loom::index::ult(row, rows);
    float partial = 0.0f;
    if (is_route) {
      loom::assume(loom::predicate::lt(row, rows));
      Index bounded_row = row;
      partial = route_partial(token, bounded_row, rows, lane, input,
                              route_weight);
    } else {
      partial = route_partial(token, c0_index, c1_index, lane, input,
                              shared_weight);
    }
    float sum = loom::kernel::subgroup::reduce::addf(partial);
    bool leader = lane == c0_index;
    if (leader) {
      Offset origin{0};
      if (is_route) {
        loom::assume(loom::predicate::lt(row, rows));
        Index bounded_row = row;
        auto logits_f32 = loom::buffer::cast<float>(logits);
        auto output = loom::buffer::view<loom::type::dynamic,
                                         loom::type::dynamic>(
            logits_f32, origin, loom::type::indices{tokens, rows});
        loom::view::store(sum, output, token, bounded_row);
      } else {
        float c1 = 1.0f;
        float negative = -sum;
        float exponential = loom::scalar::approximate::expf(negative);
        float denominator = c1 + exponential;
        float sigmoid = c1 / denominator;
        auto gate_f32 = loom::buffer::cast<float>(gate);
        auto output = loom::buffer::view<loom::type::dynamic>(
            gate_f32, origin, loom::type::indices{tokens});
        loom::view::store(sigmoid, output, token);
      }
    }
  }
}

static loom::kernel::configuration configure_route_project_shared(
    Index active_rows) {
  QwenExperts experts = qwen_experts();
  Index tile{4};
  Index tail{3};
  Index rounded = active_rows + tail;
  Index batches = rounded / tile;
  Index c1{1};
  Index rows = experts.experts + c1;
  Index units = loom::target::execution::unit_count();
  Index workers = flash_next_token_workers(batches, rows, units);
  return {{loom::index::cast<unsigned>(rows),
           loom::index::cast<unsigned>(workers), 1u},
          {128u, 1u, 1u}};
}

[[loom::kernel(configure_route_project_shared),
  loom::symbol("route_project_shared")]]
void route_project_shared(Bytes span_arg, Bytes input_arg,
                          Bytes route_weight_arg, Bytes shared_weight_arg,
                          Bytes logits_arg, Bytes gate_arg)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  route_shared_row(span_arg, input_arg, route_weight_arg, shared_weight_arg,
                   logits_arg, gate_arg);
}

// Selecting logits before normalizing cancels the full softmax denominator.
// Ties choose the lower expert ID; selected probabilities remain F32.
static loom::kernel::configuration configure_route_select(Index active_rows) {
  QwenExperts experts = qwen_experts();
  Index scores_per_worker{2};
  Index threads = experts.experts / scores_per_worker;
  Index c1{1};
  Index units = loom::target::execution::unit_count();
  Index workers = flash_next_token_workers(active_rows, c1, units);
  return {{loom::index::cast<unsigned>(workers), 1u, 1u},
          {loom::index::cast<unsigned>(threads), 1u, 1u}};
}

[[loom::kernel(configure_route_select), loom::symbol("route_select")]]
void route_select(Bytes span_arg, Bytes logits_arg, Bytes ids_arg,
                  Bytes weights_arg)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  Bytes span = loom::buffer::assume::noalias(span_arg);
  Bytes logits = loom::buffer::assume::noalias(logits_arg);
  Bytes ids = loom::buffer::assume::noalias(ids_arg);
  Bytes weights = loom::buffer::assume::noalias(weights_arg);
  Index tokens = flash_next_token_count;
  Index end = read_epoch_token_count(span, tokens);
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers =
      static_cast<Index>(loom::kernel::workgroup::count.x);
  for (Index token = worker; token < end; token = token + workers) {
    loom::assume(loom::predicate::ge(token, 0) &&
                 loom::predicate::lt(token, end));
    Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
    Index c0_index{0};
    Index c1{1};
    QwenExperts experts = qwen_experts();
    Index routes = experts.routes;
    Index threads =
        static_cast<Index>(loom::kernel::workgroup::size.x);
    Offset origin{0};
    Index second = thread + threads;
    unsigned int first_id = loom::index::cast<unsigned int>(thread);
    unsigned int second_id = loom::index::cast<unsigned int>(second);
    unsigned int largest_id = 2147483647u;
    float negative_infinity = -__builtin_inff();
    float c0 = 0.0f;
    auto logits_f32 = loom::buffer::cast<float>(logits);
    auto logits_view = loom::buffer::view<loom::type::dynamic,
                                          loom::type::dynamic>(
        logits_f32, origin, loom::type::indices{tokens, experts.experts});
    auto ids_i32 = loom::buffer::cast<unsigned int>(ids);
    auto ids_view = loom::buffer::view<loom::type::dynamic,
                                       loom::type::dynamic>(
        ids_i32, origin, loom::type::indices{tokens, routes});
    auto weights_f32 = loom::buffer::cast<float>(weights);
    auto weights_view = loom::buffer::view<loom::type::dynamic,
                                           loom::type::dynamic>(
        weights_f32, origin, loom::type::indices{tokens, routes});
    float first_score =
        loom::view::load(logits_view, token, thread);
    float second_score =
        loom::view::load(logits_view, token, second);
    // One lane retains each selected pair until softmax finishes.
    // Global output is publication, not temporary score/exponential storage.
    float first = first_score;
    float other = second_score;
    float owned_score = c0;
    unsigned int owned_id = largest_id;
    for (Index selection = c0_index; selection < routes;
         selection = selection + c1) {
      bool second_precedes = other > first;
      float local_score = second_precedes ? other : first;
      unsigned int local_id = second_precedes ? second_id : first_id;
      float score = loom::kernel::workgroup::reduce::maxnumf(local_score);
      bool has_score = local_score == score;
      unsigned int candidate_id = has_score ? local_id : largest_id;
      unsigned int selected_id =
          loom::kernel::workgroup::reduce::minui(candidate_id);
      bool owns_selection = thread == selection;
      float next_score = owns_selection ? score : owned_score;
      unsigned int next_id = owns_selection ? selected_id : owned_id;
      bool selected_first = selected_id == first_id;
      bool selected_second = selected_id == second_id;
      float next_first = selected_first ? negative_infinity : first;
      float next_second = selected_second ? negative_infinity : other;
      first = next_first;
      other = next_second;
      owned_score = next_score;
      owned_id = next_id;
    }
    Index wave_width{32};
    bool first_wave = loom::index::ult(thread, wave_width);
    if (first_wave) {
      int c0_i32 = 0;
      float maximum =
          loom::kernel::subgroup::broadcast(owned_score, static_cast<unsigned>(c0_i32));
      float shifted = owned_score - maximum;
      float exponential = loom::scalar::approximate::expf(shifted);
      // Preserve the original selection-ordered F32 denominator. Every lane
      // remains active while broadcasting the retained exponentials.
      float sum = c0;
      for (Index selection = c0_index; selection < routes;
           selection = selection + c1) {
        int source_lane = loom::index::cast<int>(selection);
        float term = loom::kernel::subgroup::broadcast(
            exponential, static_cast<unsigned>(source_lane));
        sum = sum + term;
      }
      bool publishes = loom::index::ult(thread, routes);
      if (publishes) {
        float normalized = exponential / sum;
        loom::view::store(owned_id, ids_view, token, thread);
        loom::view::store(normalized, weights_view, token, thread);
      }
    }
  }
}
