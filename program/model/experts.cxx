// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Routed-expert W8A8 block-scaled contractions and combine.

#include "model_math.h"

[[loom::symbol("qwen_coder_expert_workers"), loom::inline]]
Index qwen_expert_workers(Index work, Index per_worker) {
  Index rounding = per_worker - Index{1};
  Index rounded = work + rounding;
  Index needed = rounded / per_worker;
  Index capped = loom::index::min(needed, Index{1024});
  return loom::index::max(capped, Index{1});
}

[[loom::symbol("qwen_coder_expert_task_count"), loom::inline]]
Index qwen_expert_task_count(loom::type::buffer<int> tasks) {
  auto header = loom::buffer::view<1>(tasks, {});
  int word = loom::view::load(header, Index{0});
  Index value = loom::index::cast(word);
  loom::assume(loom::predicate::range(value, 0, 2147483647));
  return value;
}

template <class RecordsView>
static LOOM_INLINE Index load_route(RecordsView records, Index task, Index col,
                                    Index last_route) {
  int word = loom::view::load(records, task, col);
  Index route = loom::index::cast(word);
  loom::assume(loom::predicate::range(route, 0, last_route));
  return route;
}

static LOOM_INLINE Index route_token(Index route, Index last_token) {
  Index tok = route / Index{10};
  loom::assume(loom::predicate::range(tok, 0, last_token));
  return tok;
}

template <class XCodesView, class XScalesView>
static LOOM_INLINE Float4 expert_route_term(Index tok, Index b, Index channel,
                                            Float4 wf, float ws,
                                            XCodesView xview,
                                            XScalesView xsview) {
  F8x4 xv = loom::vector::load<F8x4>(
      xview, loom::type::indices{tok, channel});
  Float4 xf = loom::convert<Float4>(xv);
  Float4 prod = xf * wf;
  float xs = loom::view::load(xsview, tok, b);
  float factor = xs * ws;
  Float4 fv = factor;
  return prod * fv;
}

// --- Routed-expert gate/up ------------------------------------------------

static loom::kernel::configuration configure_expert_gate_up(Index work_count) {
  auto capacity = flash_next_token_count;
  Index records = work_count;
  loom::assume(loom::predicate::range(records, 0, 327680));
  Index total = records * Index{512};
  Index workers = qwen_expert_workers(total, Index{8});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {256u, 1u, 1u}};
}

[[loom::kernel(configure_expert_gate_up),
  loom::symbol("qwen_coder_expert_gate_up")]]
void qwen_expert_gate_up(
    loom::type::buffer<int> epoch, loom::type::buffer<int> tasks,
    loom::type::buffer<const loom::type::float8_e4m3fn_t> xcodes,
    loom::type::buffer<const float> xscales,
    loom::type::buffer<unsigned char> gate_bank, Offset gate_origin,
    loom::type::buffer<unsigned char> up_bank, Offset up_origin,
    loom::type::buffer<unsigned char> spill_gate,
    loom::type::buffer<unsigned char> spill_up, Index split_arg,
    loom::type::buffer<std::bfloat16_t> hidden)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  auto capacity = flash_next_token_count;
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index token_value = loom::index::cast(word);
  loom::assume(loom::predicate::range(token_value, 0, capacity));
  Index tokens = token_value;
  Index route_capacity = capacity * Index{10};
  Index last_token = capacity - Index{1};
  Index last_route = route_capacity - Index{1};
  Index routes = tokens * Index{10};
  Index full_records = routes / Index{8};
  Index population = full_records + Index{512};
  bool smaller = loom::index::ult(routes, population);
  Index record_max = smaller ? routes : population;
  loom::assume(loom::predicate::range(record_max, 1, 2147483647));
  auto task_header = loom::buffer::view<1>(tasks, {});
  int task_word = loom::view::load(task_header, Index{0});
  Index task_value = loom::index::cast(task_word);
  Index record_count = task_value;
  loom::assume(loom::predicate::range(record_count, 0, record_max));
  auto records = loom::buffer::view<327680, 10>(tasks, Offset{4}, {});
  Index total = record_count * Index{512};
  loom::assume(loom::predicate::range(total, 0, 167772160));
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index wave_raw = static_cast<Index>(loom::kernel::subgroup::id());
  loom::assume(loom::predicate::range(wave_raw, 0, 7));
  Index wave = wave_raw;
  Index lane_raw = static_cast<Index>(loom::kernel::subgroup::lane_id());
  loom::assume(loom::predicate::range(lane_raw, 0, 31));
  Index lane = lane_raw;
  Index global = worker * Index{8} + wave;
  Index stride = workers * Index{8};

  auto xview = loom::buffer::view<loom::type::dynamic, 2048>(
      xcodes, loom::type::indices{capacity});
  auto xsview = loom::buffer::view<loom::type::dynamic, 16>(
      xscales, loom::type::indices{capacity});
  auto hview = loom::buffer::view<loom::type::dynamic, 512>(
      hidden, loom::type::indices{route_capacity});
  Index split = split_arg;
  loom::assume(loom::predicate::range(split, 0, 512));
  Float4 zero = Float4{0.0f, 0.0f, 0.0f, 0.0f};

  for (Index work = global; work < total; work = work + stride) {
    Index current = work;
    loom::assume(loom::predicate::range(current, 0, total));
    Index task = current / Index{512};
    Index channel = current % Index{512};
    loom::assume(loom::predicate::range(task, 0, 327679));
    loom::assume(loom::predicate::range(channel, 0, 511));
    int slot_word = loom::view::load(records, task, Index{0});
    int live_word = loom::view::load(records, task, Index{1});
    Index slot_value0 = loom::index::cast(slot_word);
    Index live_value0 = loom::index::cast(live_word);
    Index slot_value = slot_value0;
    loom::assume(loom::predicate::range(slot_value, 0, 511));
    Index live = live_value0;
    loom::assume(loom::predicate::range(live, 1, 8));
    Index route0 = load_route(records, task, Index{2}, last_route);
    Index tok0 = route_token(route0, last_token);
    bool separated = loom::index::ult(split, Index{512});
    bool suffix = loom::index::uge(slot_value, split);
    bool temporary = separated && suffix;
    Index base_slot = temporary ? split : Index{0};
    Index local = slot_value - base_slot;
    loom::assume(loom::predicate::range(local, 0, 511));
    auto gate_buffer = temporary ? spill_gate : gate_bank;
    auto up_buffer = temporary ? spill_up : up_bank;
    Offset gate_base = temporary ? Offset{0} : gate_origin;
    Offset up_base = temporary ? Offset{0} : up_origin;
    Offset record_delta = loom::index::scale(local, Offset{1048704});
    Offset g_record = gate_base + record_delta;
    Offset u_record = up_base + record_delta;
    Offset g_scale_origin = g_record + Offset{1048576};
    Offset u_scale_origin = u_record + Offset{1048576};
    auto gate_f8 =
        loom::buffer::cast<const loom::type::float8_e4m3fn_t>(gate_buffer);
    auto up_f8 =
        loom::buffer::cast<const loom::type::float8_e4m3fn_t>(up_buffer);
    auto gate_bf = loom::buffer::cast<const std::bfloat16_t>(gate_buffer);
    auto up_bf = loom::buffer::cast<const std::bfloat16_t>(up_buffer);
    auto g_mat = loom::buffer::view<512, 2048>(gate_f8, g_record, {});
    auto u_mat = loom::buffer::view<512, 2048>(up_f8, u_record, {});
    auto g_sc = loom::buffer::view<4, 16>(gate_bf, g_scale_origin, {});
    auto u_sc = loom::buffer::view<4, 16>(up_bf, u_scale_origin, {});
    Index rowblock = channel / Index{128};
    loom::assume(loom::predicate::range(rowblock, 0, 3));
    Index within = lane * Index{4};
    bool single = live == Index{1};

    if (single) {
      Float4 gs = zero;
      Float4 us = zero;
      for (Index b = Index{0}; b < Index{16}; b = b + Index{1}) {
        loom::assume(loom::predicate::range(b, 0, 15));
        Index kchannel = b * Index{128} + within;
        loom::assume(loom::predicate::range(kchannel, 0, 2044));
        F8x4 wgq = loom::vector::load<F8x4>(
            g_mat, loom::type::indices{channel, kchannel});
        F8x4 wuq = loom::vector::load<F8x4>(
            u_mat, loom::type::indices{channel, kchannel});
        Float4 wg = loom::convert<Float4>(wgq);
        Float4 wu = loom::convert<Float4>(wuq);
        auto wsg0 = loom::view::load(g_sc, rowblock, b);
        auto wsu0 = loom::view::load(u_sc, rowblock, b);
        float wsg = static_cast<float>(wsg0);
        float wsu = static_cast<float>(wsu0);
        F8x4 xv = loom::vector::load<F8x4>(
            xview, loom::type::indices{tok0, kchannel});
        Float4 xf = loom::convert<Float4>(xv);
        Float4 pg = xf * wg;
        Float4 pu = xf * wu;
        float xs = loom::view::load(xsview, tok0, b);
        float fg = xs * wsg;
        float fu = xs * wsu;
        Float4 fgv = fg;
        Float4 fuv = fu;
        Float4 sgp = pg * fgv;
        Float4 sup = pu * fuv;
        gs = gs + sgp;
        us = us + sup;
      }
      float pg0 = loom::vector::reduce::addf(gs, 0.0f);
      float pu0 = loom::vector::reduce::addf(us, 0.0f);
      float gs0 = loom::kernel::subgroup::reduce::addf(pg0);
      float us0 = loom::kernel::subgroup::reduce::addf(pu0);
      float ng0 = -gs0;
      float ex0 = loom::scalar::approximate::expf(ng0);
      float den0 = 1.0f + ex0;
      float silu0 = gs0 / den0;
      float prod0 = silu0 * us0;
      loom::view::store(static_cast<std::bfloat16_t>(prod0), hview, route0,
                        channel);
    } else {
      Index route1 = load_route(records, task, Index{3}, last_route);
      Index tok1 = route_token(route1, last_token);
      Index route2 = load_route(records, task, Index{4}, last_route);
      Index tok2 = route_token(route2, last_token);
      Index route3 = load_route(records, task, Index{5}, last_route);
      Index tok3 = route_token(route3, last_token);
      Index route4 = load_route(records, task, Index{6}, last_route);
      Index tok4 = route_token(route4, last_token);
      Index route5 = load_route(records, task, Index{7}, last_route);
      Index tok5 = route_token(route5, last_token);
      Index route6 = load_route(records, task, Index{8}, last_route);
      Index tok6 = route_token(route6, last_token);
      Index route7 = load_route(records, task, Index{9}, last_route);
      Index tok7 = route_token(route7, last_token);
      bool has2 = loom::index::uge(live, Index{3});
      bool has3 = loom::index::uge(live, Index{4});
      bool has4 = loom::index::uge(live, Index{5});
      bool has5 = loom::index::uge(live, Index{6});
      bool has6 = loom::index::uge(live, Index{7});
      bool has7 = loom::index::uge(live, Index{8});

      Float4 g0 = zero, g1 = zero, g2 = zero, g3 = zero;
      Float4 g4 = zero, g5 = zero, g6 = zero, g7 = zero;
      for (Index b = Index{0}; b < Index{16}; b = b + Index{1}) {
        loom::assume(loom::predicate::range(b, 0, 15));
        Index kchannel = b * Index{128} + within;
        loom::assume(loom::predicate::range(kchannel, 0, 2044));
        F8x4 wgq = loom::vector::load<F8x4>(
            g_mat, loom::type::indices{channel, kchannel});
        Float4 wg = loom::convert<Float4>(wgq);
        auto wsg0 = loom::view::load(g_sc, rowblock, b);
        float wsg = static_cast<float>(wsg0);
        g0 = g0 + expert_route_term(tok0, b, kchannel, wg, wsg, xview, xsview);
        g1 = g1 + expert_route_term(tok1, b, kchannel, wg, wsg, xview, xsview);
        if (has2)
          g2 = g2 +
               expert_route_term(tok2, b, kchannel, wg, wsg, xview, xsview);
        if (has3)
          g3 = g3 +
               expert_route_term(tok3, b, kchannel, wg, wsg, xview, xsview);
        if (has4)
          g4 = g4 +
               expert_route_term(tok4, b, kchannel, wg, wsg, xview, xsview);
        if (has5)
          g5 = g5 +
               expert_route_term(tok5, b, kchannel, wg, wsg, xview, xsview);
        if (has6)
          g6 = g6 +
               expert_route_term(tok6, b, kchannel, wg, wsg, xview, xsview);
        if (has7)
          g7 = g7 +
               expert_route_term(tok7, b, kchannel, wg, wsg, xview, xsview);
      }
      float pg0 = loom::vector::reduce::addf(g0, 0.0f);
      float gs0 = loom::kernel::subgroup::reduce::addf(pg0);
      float pg1 = loom::vector::reduce::addf(g1, 0.0f);
      float gs1 = loom::kernel::subgroup::reduce::addf(pg1);
      float gs2 = 0.0f, gs3 = 0.0f, gs4 = 0.0f, gs5 = 0.0f, gs6 = 0.0f,
            gs7 = 0.0f;
      if (has2) {
        float p = loom::vector::reduce::addf(g2, 0.0f);
        gs2 = loom::kernel::subgroup::reduce::addf(p);
      }
      if (has3) {
        float p = loom::vector::reduce::addf(g3, 0.0f);
        gs3 = loom::kernel::subgroup::reduce::addf(p);
      }
      if (has4) {
        float p = loom::vector::reduce::addf(g4, 0.0f);
        gs4 = loom::kernel::subgroup::reduce::addf(p);
      }
      if (has5) {
        float p = loom::vector::reduce::addf(g5, 0.0f);
        gs5 = loom::kernel::subgroup::reduce::addf(p);
      }
      if (has6) {
        float p = loom::vector::reduce::addf(g6, 0.0f);
        gs6 = loom::kernel::subgroup::reduce::addf(p);
      }
      if (has7) {
        float p = loom::vector::reduce::addf(g7, 0.0f);
        gs7 = loom::kernel::subgroup::reduce::addf(p);
      }

      Float4 u0 = zero, u1 = zero, u2 = zero, u3 = zero;
      Float4 u4 = zero, u5 = zero, u6 = zero, u7 = zero;
      for (Index b = Index{0}; b < Index{16}; b = b + Index{1}) {
        loom::assume(loom::predicate::range(b, 0, 15));
        Index kchannel = b * Index{128} + within;
        loom::assume(loom::predicate::range(kchannel, 0, 2044));
        F8x4 wuq = loom::vector::load<F8x4>(
            u_mat, loom::type::indices{channel, kchannel});
        Float4 wu = loom::convert<Float4>(wuq);
        auto wsu0 = loom::view::load(u_sc, rowblock, b);
        float wsu = static_cast<float>(wsu0);
        u0 = u0 + expert_route_term(tok0, b, kchannel, wu, wsu, xview, xsview);
        u1 = u1 + expert_route_term(tok1, b, kchannel, wu, wsu, xview, xsview);
        if (has2)
          u2 = u2 +
               expert_route_term(tok2, b, kchannel, wu, wsu, xview, xsview);
        if (has3)
          u3 = u3 +
               expert_route_term(tok3, b, kchannel, wu, wsu, xview, xsview);
        if (has4)
          u4 = u4 +
               expert_route_term(tok4, b, kchannel, wu, wsu, xview, xsview);
        if (has5)
          u5 = u5 +
               expert_route_term(tok5, b, kchannel, wu, wsu, xview, xsview);
        if (has6)
          u6 = u6 +
               expert_route_term(tok6, b, kchannel, wu, wsu, xview, xsview);
        if (has7)
          u7 = u7 +
               expert_route_term(tok7, b, kchannel, wu, wsu, xview, xsview);
      }
      float pu0 = loom::vector::reduce::addf(u0, 0.0f);
      float us0 = loom::kernel::subgroup::reduce::addf(pu0);
      float pu1 = loom::vector::reduce::addf(u1, 0.0f);
      float us1 = loom::kernel::subgroup::reduce::addf(pu1);

      float ng0 = -gs0;
      float ex0 = loom::scalar::approximate::expf(ng0);
      float den0 = 1.0f + ex0;
      float silu0 = gs0 / den0;
      float prod0 = silu0 * us0;
      loom::view::store(static_cast<std::bfloat16_t>(prod0), hview, route0,
                        channel);
      float ng1 = -gs1;
      float ex1 = loom::scalar::approximate::expf(ng1);
      float den1 = 1.0f + ex1;
      float silu1 = gs1 / den1;
      float prod1 = silu1 * us1;
      loom::view::store(static_cast<std::bfloat16_t>(prod1), hview, route1,
                        channel);
      if (has2) {
        float pu2 = loom::vector::reduce::addf(u2, 0.0f);
        float us2 = loom::kernel::subgroup::reduce::addf(pu2);
        float ng2 = -gs2;
        float ex2 = loom::scalar::approximate::expf(ng2);
        float den2 = 1.0f + ex2;
        float silu2 = gs2 / den2;
        float prod2 = silu2 * us2;
        loom::view::store(static_cast<std::bfloat16_t>(prod2), hview, route2,
                          channel);
      }
      if (has3) {
        float pu3 = loom::vector::reduce::addf(u3, 0.0f);
        float us3 = loom::kernel::subgroup::reduce::addf(pu3);
        float ng3 = -gs3;
        float ex3 = loom::scalar::approximate::expf(ng3);
        float den3 = 1.0f + ex3;
        float silu3 = gs3 / den3;
        float prod3 = silu3 * us3;
        loom::view::store(static_cast<std::bfloat16_t>(prod3), hview, route3,
                          channel);
      }
      if (has4) {
        float pu4 = loom::vector::reduce::addf(u4, 0.0f);
        float us4 = loom::kernel::subgroup::reduce::addf(pu4);
        float ng4 = -gs4;
        float ex4 = loom::scalar::approximate::expf(ng4);
        float den4 = 1.0f + ex4;
        float silu4 = gs4 / den4;
        float prod4 = silu4 * us4;
        loom::view::store(static_cast<std::bfloat16_t>(prod4), hview, route4,
                          channel);
      }
      if (has5) {
        float pu5 = loom::vector::reduce::addf(u5, 0.0f);
        float us5 = loom::kernel::subgroup::reduce::addf(pu5);
        float ng5 = -gs5;
        float ex5 = loom::scalar::approximate::expf(ng5);
        float den5 = 1.0f + ex5;
        float silu5 = gs5 / den5;
        float prod5 = silu5 * us5;
        loom::view::store(static_cast<std::bfloat16_t>(prod5), hview, route5,
                          channel);
      }
      if (has6) {
        float pu6 = loom::vector::reduce::addf(u6, 0.0f);
        float us6 = loom::kernel::subgroup::reduce::addf(pu6);
        float ng6 = -gs6;
        float ex6 = loom::scalar::approximate::expf(ng6);
        float den6 = 1.0f + ex6;
        float silu6 = gs6 / den6;
        float prod6 = silu6 * us6;
        loom::view::store(static_cast<std::bfloat16_t>(prod6), hview, route6,
                          channel);
      }
      if (has7) {
        float pu7 = loom::vector::reduce::addf(u7, 0.0f);
        float us7 = loom::kernel::subgroup::reduce::addf(pu7);
        float ng7 = -gs7;
        float ex7 = loom::scalar::approximate::expf(ng7);
        float den7 = 1.0f + ex7;
        float silu7 = gs7 / den7;
        float prod7 = silu7 * us7;
        loom::view::store(static_cast<std::bfloat16_t>(prod7), hview, route7,
                          channel);
      }
    }
  }
}

// --- Routed-expert down ---------------------------------------------------

static loom::kernel::configuration configure_expert_down(Index work_count) {
  auto capacity = flash_next_token_count;
  Index records = work_count;
  loom::assume(loom::predicate::range(records, 0, 327680));
  Index total = records * Index{2048};
  Index workers = qwen_expert_workers(total, Index{8});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {256u, 1u, 1u}};
}

[[loom::kernel(configure_expert_down), loom::symbol("qwen_coder_expert_down")]]
void qwen_expert_down(
    loom::type::buffer<int> epoch, loom::type::buffer<int> tasks,
    loom::type::buffer<const loom::type::float8_e4m3fn_t> xcodes,
    loom::type::buffer<const float> xscales,
    loom::type::buffer<unsigned char> down_bank, Offset down_origin,
    loom::type::buffer<unsigned char> spill_down, Index split_arg,
    loom::type::buffer<std::bfloat16_t> output)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  auto capacity = flash_next_token_count;
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index token_value = loom::index::cast(word);
  loom::assume(loom::predicate::range(token_value, 0, capacity));
  Index tokens = token_value;
  Index route_capacity = capacity * Index{10};
  Index last_token = capacity - Index{1};
  Index last_route = route_capacity - Index{1};
  Index routes = tokens * Index{10};
  Index full_records = routes / Index{8};
  Index population = full_records + Index{512};
  bool smaller = loom::index::ult(routes, population);
  Index record_max = smaller ? routes : population;
  loom::assume(loom::predicate::range(record_max, 1, 2147483647));
  auto task_header = loom::buffer::view<1>(tasks, {});
  int task_word = loom::view::load(task_header, Index{0});
  Index task_value = loom::index::cast(task_word);
  Index record_count = task_value;
  loom::assume(loom::predicate::range(record_count, 0, record_max));
  auto records = loom::buffer::view<327680, 10>(tasks, Offset{4}, {});
  Index total = record_count * Index{2048};
  loom::assume(loom::predicate::range(total, 0, 167772160));
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index wave_raw = static_cast<Index>(loom::kernel::subgroup::id());
  loom::assume(loom::predicate::range(wave_raw, 0, 7));
  Index wave = wave_raw;
  Index lane_raw = static_cast<Index>(loom::kernel::subgroup::lane_id());
  loom::assume(loom::predicate::range(lane_raw, 0, 31));
  Index lane = lane_raw;
  Index global = worker * Index{8} + wave;
  Index stride = workers * Index{8};

  auto xview = loom::buffer::view<loom::type::dynamic, 512>(
      xcodes, loom::type::indices{route_capacity});
  auto xsview = loom::buffer::view<loom::type::dynamic, 4>(
      xscales, loom::type::indices{route_capacity});
  auto oview = loom::buffer::view<loom::type::dynamic, 2048>(
      output, loom::type::indices{route_capacity});
  Index split = split_arg;
  loom::assume(loom::predicate::range(split, 0, 512));
  Float4 zero = Float4{0.0f, 0.0f, 0.0f, 0.0f};

  for (Index work = global; work < total; work = work + stride) {
    Index current = work;
    loom::assume(loom::predicate::range(current, 0, total));
    Index task = current / Index{2048};
    Index channel = current % Index{2048};
    loom::assume(loom::predicate::range(task, 0, 327679));
    loom::assume(loom::predicate::range(channel, 0, 2047));
    int slot_word = loom::view::load(records, task, Index{0});
    int live_word = loom::view::load(records, task, Index{1});
    Index slot_value0 = loom::index::cast(slot_word);
    Index live_value0 = loom::index::cast(live_word);
    Index slot_value = slot_value0;
    loom::assume(loom::predicate::range(slot_value, 0, 511));
    Index live = live_value0;
    loom::assume(loom::predicate::range(live, 1, 8));
    Index route0 = load_route(records, task, Index{2}, last_route);
    bool separated = loom::index::ult(split, Index{512});
    bool suffix = loom::index::uge(slot_value, split);
    bool temporary = separated && suffix;
    Index base_slot = temporary ? split : Index{0};
    Index local = slot_value - base_slot;
    loom::assume(loom::predicate::range(local, 0, 511));
    auto down_buffer = temporary ? spill_down : down_bank;
    Offset down_base = temporary ? Offset{0} : down_origin;
    Offset record_delta = loom::index::scale(local, Offset{1048704});
    Offset d_record = down_base + record_delta;
    Offset d_scale_origin = d_record + Offset{1048576};
    auto down_f8 =
        loom::buffer::cast<const loom::type::float8_e4m3fn_t>(down_buffer);
    auto down_bf = loom::buffer::cast<const std::bfloat16_t>(down_buffer);
    auto d_mat = loom::buffer::view<2048, 512>(down_f8, d_record, {});
    auto d_sc = loom::buffer::view<16, 4>(down_bf, d_scale_origin, {});
    Index rowblock = channel / Index{128};
    loom::assume(loom::predicate::range(rowblock, 0, 15));
    Index within = lane * Index{4};
    bool single = live == Index{1};

    if (single) {
      Float4 d0 = zero;
      for (Index b = Index{0}; b < Index{4}; b = b + Index{1}) {
        loom::assume(loom::predicate::range(b, 0, 3));
        Index kchannel = b * Index{128} + within;
        loom::assume(loom::predicate::range(kchannel, 0, 508));
        F8x4 wdq = loom::vector::load<F8x4>(
            d_mat, loom::type::indices{channel, kchannel});
        Float4 wd = loom::convert<Float4>(wdq);
        auto wsd0 = loom::view::load(d_sc, rowblock, b);
        float wsd = static_cast<float>(wsd0);
        d0 = d0 +
             expert_route_term(route0, b, kchannel, wd, wsd, xview, xsview);
      }
      float pd0 = loom::vector::reduce::addf(d0, 0.0f);
      float vr0 = loom::kernel::subgroup::reduce::addf(pd0);
      loom::view::store(static_cast<std::bfloat16_t>(vr0), oview, route0,
                        channel);
    } else {
      Index route1 = load_route(records, task, Index{3}, last_route);
      Index route2 = load_route(records, task, Index{4}, last_route);
      Index route3 = load_route(records, task, Index{5}, last_route);
      Index route4 = load_route(records, task, Index{6}, last_route);
      Index route5 = load_route(records, task, Index{7}, last_route);
      Index route6 = load_route(records, task, Index{8}, last_route);
      Index route7 = load_route(records, task, Index{9}, last_route);
      bool has2 = loom::index::uge(live, Index{3});
      bool has3 = loom::index::uge(live, Index{4});
      bool has4 = loom::index::uge(live, Index{5});
      bool has5 = loom::index::uge(live, Index{6});
      bool has6 = loom::index::uge(live, Index{7});
      bool has7 = loom::index::uge(live, Index{8});

      Float4 d0 = zero, d1 = zero, d2 = zero, d3 = zero;
      Float4 d4 = zero, d5 = zero, d6 = zero, d7 = zero;
      for (Index b = Index{0}; b < Index{4}; b = b + Index{1}) {
        loom::assume(loom::predicate::range(b, 0, 3));
        Index kchannel = b * Index{128} + within;
        loom::assume(loom::predicate::range(kchannel, 0, 508));
        F8x4 wdq = loom::vector::load<F8x4>(
            d_mat, loom::type::indices{channel, kchannel});
        Float4 wd = loom::convert<Float4>(wdq);
        auto wsd0 = loom::view::load(d_sc, rowblock, b);
        float wsd = static_cast<float>(wsd0);
        d0 = d0 +
             expert_route_term(route0, b, kchannel, wd, wsd, xview, xsview);
        d1 = d1 +
             expert_route_term(route1, b, kchannel, wd, wsd, xview, xsview);
        if (has2)
          d2 = d2 +
               expert_route_term(route2, b, kchannel, wd, wsd, xview, xsview);
        if (has3)
          d3 = d3 +
               expert_route_term(route3, b, kchannel, wd, wsd, xview, xsview);
        if (has4)
          d4 = d4 +
               expert_route_term(route4, b, kchannel, wd, wsd, xview, xsview);
        if (has5)
          d5 = d5 +
               expert_route_term(route5, b, kchannel, wd, wsd, xview, xsview);
        if (has6)
          d6 = d6 +
               expert_route_term(route6, b, kchannel, wd, wsd, xview, xsview);
        if (has7)
          d7 = d7 +
               expert_route_term(route7, b, kchannel, wd, wsd, xview, xsview);
      }
      float pd0 = loom::vector::reduce::addf(d0, 0.0f);
      float vr0 = loom::kernel::subgroup::reduce::addf(pd0);
      loom::view::store(static_cast<std::bfloat16_t>(vr0), oview, route0,
                        channel);
      float pd1 = loom::vector::reduce::addf(d1, 0.0f);
      float vr1 = loom::kernel::subgroup::reduce::addf(pd1);
      loom::view::store(static_cast<std::bfloat16_t>(vr1), oview, route1,
                        channel);
      if (has2) {
        float p = loom::vector::reduce::addf(d2, 0.0f);
        float v = loom::kernel::subgroup::reduce::addf(p);
        loom::view::store(static_cast<std::bfloat16_t>(v), oview, route2,
                          channel);
      }
      if (has3) {
        float p = loom::vector::reduce::addf(d3, 0.0f);
        float v = loom::kernel::subgroup::reduce::addf(p);
        loom::view::store(static_cast<std::bfloat16_t>(v), oview, route3,
                          channel);
      }
      if (has4) {
        float p = loom::vector::reduce::addf(d4, 0.0f);
        float v = loom::kernel::subgroup::reduce::addf(p);
        loom::view::store(static_cast<std::bfloat16_t>(v), oview, route4,
                          channel);
      }
      if (has5) {
        float p = loom::vector::reduce::addf(d5, 0.0f);
        float v = loom::kernel::subgroup::reduce::addf(p);
        loom::view::store(static_cast<std::bfloat16_t>(v), oview, route5,
                          channel);
      }
      if (has6) {
        float p = loom::vector::reduce::addf(d6, 0.0f);
        float v = loom::kernel::subgroup::reduce::addf(p);
        loom::view::store(static_cast<std::bfloat16_t>(v), oview, route6,
                          channel);
      }
      if (has7) {
        float p = loom::vector::reduce::addf(d7, 0.0f);
        float v = loom::kernel::subgroup::reduce::addf(p);
        loom::view::store(static_cast<std::bfloat16_t>(v), oview, route7,
                          channel);
      }
    }
  }
}

// --- Routed-expert combine ------------------------------------------------

static loom::kernel::configuration configure_experts_combine(
    Index active_tokens) {
  auto capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(active_tokens, 0, capacity));
  Index capped = loom::index::min(active_tokens, Index{256});
  Index workers = loom::index::max(capped, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {256u, 1u, 1u}};
}

[[loom::kernel(configure_experts_combine),
  loom::symbol("qwen_coder_experts_combine")]]
void qwen_experts_combine(
    loom::type::buffer<int> epoch,
    loom::type::buffer<const std::bfloat16_t> routed,
    loom::type::buffer<const float> weights,
    loom::type::buffer<const std::bfloat16_t> shared,
    loom::type::buffer<const float> shared_gate,
    loom::type::buffer<std::bfloat16_t> output,
    loom::type::buffer<int> directory, int publish) {
  auto capacity = flash_next_token_count;
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index tokens = loom::index::cast(word);
  loom::assume(loom::predicate::range(tokens, 0, capacity));
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index thread_raw = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(thread_raw, 0, 255));
  Index thread = thread_raw;
  Index route_capacity = capacity * Index{10};
  Index last_token = capacity - Index{1};
  Index last_route = route_capacity - Index{1};
  auto rview = loom::buffer::view<loom::type::dynamic, 2048>(
      routed, loom::type::indices{route_capacity});
  auto wview = loom::buffer::view<loom::type::dynamic, 10>(
      weights, loom::type::indices{capacity});
  auto sview = loom::buffer::view<loom::type::dynamic, 2048>(
      shared, loom::type::indices{capacity});
  auto gview = loom::buffer::view<loom::type::dynamic>(
      shared_gate, loom::type::indices{capacity});
  auto oview = loom::buffer::view<loom::type::dynamic, 2048>(
      output, loom::type::indices{capacity});
  bool publish_word = publish != 0;
  if (publish_word) {
    auto dir = loom::buffer::view<1>(directory, {});
    bool is_first = thread == Index{0} && worker == Index{0};
    if (is_first) {
      loom::view::store(1, dir, Index{0});
    }
  }
  Index chunk = thread * Index{8};
  loom::assume(loom::predicate::range(chunk, 0, 2040));
  for (Index token = worker; token < tokens; token = token + workers) {
    Index tok = token;
    loom::assume(loom::predicate::range(tok, 0, last_token));
    float sg = loom::view::load(gview, tok);
    BFloat8 sv = loom::vector::load<BFloat8>(
        sview, loom::type::indices{tok, chunk});
    Float8 sf = loom::convert<Float8>(sv);
    Float8 sgv = sg;
    Float8 init = sf * sgv;
    Float8 acc = init;
    for (Index r = Index{0}; r < Index{10}; r = r + Index{1}) {
      loom::assume(loom::predicate::range(r, 0, 9));
      Index route0 = tok * Index{10} + r;
      Index route = route0;
      loom::assume(loom::predicate::range(route, 0, last_route));
      BFloat8 rv = loom::vector::load<BFloat8>(
          rview, loom::type::indices{route, chunk});
      Float8 rf = loom::convert<Float8>(rv);
      float wt = loom::view::load(wview, tok, r);
      Float8 wv = wt;
      acc = loom::vector::fmaf(rf, wv, acc);
    }
    BFloat8 packed = loom::convert<BFloat8>(acc);
    loom::vector::store(packed, oview, loom::type::indices{tok, chunk});
  }
}
