// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3-Coder-Next dense projections, quantization, normalization, and
// elementwise kernels. Shared templates keep the block-scaled FP8 projection
// schedule in one place across all layer shapes.

#include "model_math.h"

// --- Shared helpers ------------------------------------------------------

[[loom::inline]] Index qwen_workgroup_count(Index work, Index per_worker) {
  auto one = Index{1};
  auto rounding = per_worker - one;
  auto rounded = work + rounding;
  auto needed = rounded / per_worker;
  auto capped = loom::index::min(needed, Index{1024});
  return loom::index::max(capped, one);
}

[[loom::symbol("qwen_coder_quantize_2048_rows"), loom::inline]]
Index qwen_quantize_2048_rows(int token_word) {
  Index rows = loom::index::cast(token_word);
  auto capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(rows, 0, capacity));
  return rows;
}

[[loom::symbol("qwen_coder_quantize_4096_rows"), loom::inline]]
Index qwen_quantize_4096_rows(int token_word) {
  Index rows = loom::index::cast(token_word);
  auto capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(rows, 0, capacity));
  return rows;
}

[[loom::symbol("qwen_coder_quantize_512_rows"), loom::inline]]
Index qwen_quantize_512_rows(int token_word) {
  Index rows = loom::index::cast(token_word);
  auto capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(rows, 0, capacity));
  return rows;
}

template <loom::type::size_type Columns, class InputView, class CodeView,
          class ScaleView>
static LOOM_INLINE void quantize_block(Index row, Index blk, Index thread,
                                       InputView input, CodeView codes,
                                       ScaleView scales) {
  constexpr long long columns = static_cast<long long>(Columns);
  Index channel = blk * Index{128} + thread;
  loom::assume(loom::predicate::ge(channel, 0) && loom::predicate::lt(channel, columns));
  auto stored = loom::view::load(input, row, channel);
  float value = static_cast<float>(stored);
  float magnitude = loom::scalar::absf(value);
  float maximum = loom::kernel::workgroup::reduce::maxnumf(magnitude);
  bool positive = maximum > 1.0e-10f;
  float absmax = positive ? maximum : 1.0e-10f;
  float scale = absmax * 0.002232142857142857f;
  float scaled = value / scale;
  float hi = 448.0f;
  float lo = -448.0f;
  float clamped_hi = scaled > hi ? hi : scaled;
  float clamped = scaled < lo ? lo : clamped_hi;
  auto code = static_cast<loom::type::float8_e4m3fn_t>(clamped);
  loom::view::store(code, codes, row, channel);
  if (thread == Index{0}) {
    loom::view::store(scale, scales, row, blk);
  }
}

// --- Block quantization --------------------------------------------------

[[loom::kernel, loom::workgroup_count(1024, 1, 1),
  loom::workgroup_size(128, 1, 1),
  loom::symbol("qwen_coder_quantize_2048")]]
void qwen_quantize_2048(loom::type::buffer<int> epoch,
                        loom::type::buffer<const std::bfloat16_t> input,
                        loom::type::buffer<loom::type::float8_e4m3fn_t> codes,
                        loom::type::buffer<float> scales) {
  auto capacity = flash_next_token_count;
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index rows = qwen_quantize_2048_rows(word);
  Index total = rows * Index{16};
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index thread_raw = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(thread_raw, 0, 127));

  auto inp = loom::buffer::view<loom::type::dynamic, 2048>(
      input, loom::type::indices{capacity});
  auto code_view = loom::buffer::view<loom::type::dynamic, 2048>(
      codes, loom::type::indices{capacity});
  auto scale_view = loom::buffer::view<loom::type::dynamic, 16>(
      scales, loom::type::indices{capacity});
  for (Index task = worker; task < total; task = task + workers) {
    Index current = task;
    loom::assume(loom::predicate::range(current, 0, total));
    Index tok = current / Index{16};
    loom::assume(loom::predicate::ge(tok, 0) && loom::predicate::lt(tok, capacity));
    Index blk = current % Index{16};
    loom::assume(loom::predicate::ge(blk, 0) && loom::predicate::lt(blk, Index{16}));
    quantize_block<2048>(tok, blk, thread_raw, inp, code_view, scale_view);
  }
}

static loom::kernel::configuration configure_quantize_4096(Index active_tokens) {
  auto capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(active_tokens, 0, capacity));
  Index total = active_tokens * Index{32};
  Index workers = qwen_workgroup_count(total, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {128u, 1u, 1u}};
}

[[loom::kernel(configure_quantize_4096),
  loom::symbol("qwen_coder_quantize_4096")]]
void qwen_quantize_4096(loom::type::buffer<int> epoch,
                        loom::type::buffer<const std::bfloat16_t> input,
                        loom::type::buffer<loom::type::float8_e4m3fn_t> codes,
                        loom::type::buffer<float> scales) {
  auto capacity = flash_next_token_count;
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index rows = qwen_quantize_4096_rows(word);
  Index total = rows * Index{32};
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(thread, 0, 127));

  auto inp = loom::buffer::view<loom::type::dynamic, 4096>(
      input, loom::type::indices{capacity});
  auto code_view = loom::buffer::view<loom::type::dynamic, 4096>(
      codes, loom::type::indices{capacity});
  auto scale_view = loom::buffer::view<loom::type::dynamic, 32>(
      scales, loom::type::indices{capacity});
  for (Index task = worker; task < total; task = task + workers) {
    Index current = task;
    loom::assume(loom::predicate::range(current, 0, total));
    Index tok = current / Index{32};
    loom::assume(loom::predicate::ge(tok, 0) && loom::predicate::lt(tok, capacity));
    Index blk = current % Index{32};
    loom::assume(loom::predicate::ge(blk, 0) && loom::predicate::lt(blk, Index{32}));
    quantize_block<4096>(tok, blk, thread, inp, code_view, scale_view);
  }
}

[[loom::kernel, loom::workgroup_count(1024, 1, 1),
  loom::workgroup_size(128, 1, 1),
  loom::symbol("qwen_coder_quantize_512")]]
void qwen_quantize_512(loom::type::buffer<int> epoch,
                       loom::type::buffer<const std::bfloat16_t> input,
                       loom::type::buffer<loom::type::float8_e4m3fn_t> codes,
                       loom::type::buffer<float> scales) {
  auto capacity = flash_next_token_count;
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index rows = qwen_quantize_512_rows(word);
  Index total = rows * Index{4};
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(thread, 0, 127));

  auto inp = loom::buffer::view<loom::type::dynamic, 512>(
      input, loom::type::indices{capacity});
  auto code_view = loom::buffer::view<loom::type::dynamic, 512>(
      codes, loom::type::indices{capacity});
  auto scale_view = loom::buffer::view<loom::type::dynamic, 4>(
      scales, loom::type::indices{capacity});
  for (Index task = worker; task < total; task = task + workers) {
    Index current = task;
    loom::assume(loom::predicate::range(current, 0, total));
    Index tok = current / Index{4};
    loom::assume(loom::predicate::ge(tok, 0) && loom::predicate::lt(tok, capacity));
    Index blk = current % Index{4};
    loom::assume(loom::predicate::ge(blk, 0) && loom::predicate::lt(blk, Index{4}));
    quantize_block<512>(tok, blk, thread, inp, code_view, scale_view);
  }
}

static loom::kernel::configuration configure_quantize_routes(Index active_tokens) {
  auto capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(active_tokens, 0, capacity));
  Index total = active_tokens * Index{40};
  Index workers = qwen_workgroup_count(total, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {128u, 1u, 1u}};
}

[[loom::kernel(configure_quantize_routes),
  loom::symbol("qwen_coder_quantize_routes")]]
void qwen_quantize_routes(loom::type::buffer<int> epoch,
                          loom::type::buffer<const std::bfloat16_t> input,
                          loom::type::buffer<loom::type::float8_e4m3fn_t> codes,
                          loom::type::buffer<float> scales) {
  auto capacity = flash_next_token_count;
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index tokens = loom::index::cast(word);
  loom::assume(loom::predicate::range(tokens, 0, capacity));
  Index route_capacity = capacity * Index{10};
  Index rows = tokens * Index{10};
  Index total = rows * Index{4};
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(thread, 0, 127));

  auto inp = loom::buffer::view<loom::type::dynamic, 512>(
      input, loom::type::indices{route_capacity});
  auto code_view = loom::buffer::view<loom::type::dynamic, 512>(
      codes, loom::type::indices{route_capacity});
  auto scale_view = loom::buffer::view<loom::type::dynamic, 4>(
      scales, loom::type::indices{route_capacity});
  for (Index task = worker; task < total; task = task + workers) {
    Index current = task;
    loom::assume(loom::predicate::range(current, 0, total));
    Index row = current / Index{4};
    loom::assume(loom::predicate::ge(row, 0) && loom::predicate::lt(row, route_capacity));
    Index blk = current % Index{4};
    loom::assume(loom::predicate::ge(blk, 0) && loom::predicate::lt(blk, Index{4}));
    quantize_block<512>(row, blk, thread, inp, code_view, scale_view);
  }
}

// --- Dense block-scaled FP8 projections ----------------------------------

template <loom::type::size_type RowsN>
static loom::kernel::configuration configure_dense_fp8(Index active_tokens) {
  auto capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(active_tokens, 0, capacity));
  Index token_groups = (active_tokens + Index{3}) / Index{4};
  Index total =
      token_groups * Index{static_cast<long long>(RowsN)};
  Index workers = qwen_workgroup_count(total, Index{8});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {256u, 1u, 1u}};
}

template <loom::type::size_type RowsN, loom::type::size_type Channels,
          loom::type::size_type Blocks, loom::type::size_type RowBlocks>
static LOOM_INLINE void dense_fp8_projection(
    loom::type::buffer<int> epoch,
    loom::type::buffer<const loom::type::float8_e4m3fn_t> codes,
    loom::type::buffer<const float> xscales,
    loom::type::buffer<const loom::type::float8_e4m3fn_t> weight,
    loom::type::buffer<const std::bfloat16_t> wscales,
    loom::type::buffer<std::bfloat16_t> output) {
  constexpr long long rows_n_value = static_cast<long long>(RowsN);
  constexpr long long blocks_value = static_cast<long long>(Blocks);
  constexpr long long row_blocks_value = static_cast<long long>(RowBlocks);
  auto capacity = flash_next_token_count;
  auto header = loom::buffer::view<3>(epoch, {});
  int header_word = loom::view::load(header, Index{0});
  Index tokens = loom::index::cast(header_word);
  loom::assume(loom::predicate::range(tokens, 0, capacity));
  Index token_groups = (tokens + Index{3}) / Index{4};
  Index rows_n = Index{rows_n_value};
  Index total = token_groups * rows_n;
  Index blocks = Index{blocks_value};

  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index wave = static_cast<Index>(loom::kernel::subgroup::id());
  loom::assume(loom::predicate::range(wave, 0, 7));
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  loom::assume(loom::predicate::range(lane, 0, 31));
  Index global = worker * Index{8} + wave;
  Index stride = workers * Index{8};

  auto xview = loom::buffer::view<loom::type::dynamic, Channels>(
      codes, loom::type::indices{capacity});
  auto xsview = loom::buffer::view<loom::type::dynamic, Blocks>(
      xscales, loom::type::indices{capacity});
  auto wview = loom::buffer::view<RowsN, Channels>(weight, {});
  auto wsview = loom::buffer::view<RowBlocks, Blocks>(wscales, {});
  auto oview = loom::buffer::view<loom::type::dynamic, RowsN>(
      output, loom::type::indices{capacity});

  Index last_channel =
      Index{static_cast<long long>(Channels - 4)};
  Float4 zero = Float4{0.0f, 0.0f, 0.0f, 0.0f};

  for (Index task = global; task < total; task = task + stride) {
    Index current = task;
    loom::assume(loom::predicate::range(current, 0, total));
    Index group = current / rows_n;
    loom::assume(loom::predicate::ge(group, 0) && loom::predicate::lt(group, token_groups));
    Index row = current % rows_n;
    loom::assume(loom::predicate::ge(row, 0) && loom::predicate::lt(row, rows_n));
    Index tok0 = group * Index{4};
    loom::assume(loom::predicate::ge(tok0, 0) && loom::predicate::lt(tok0, capacity));

    Index tok1_raw = tok0 + Index{1};
    Index tok2_raw = tok0 + Index{2};
    Index tok3_raw = tok0 + Index{3};
    bool has1 = loom::index::ult(tok1_raw, tokens);
    bool has2 = loom::index::ult(tok2_raw, tokens);
    bool has3 = loom::index::ult(tok3_raw, tokens);
    Index tok1 = has1 ? tok1_raw : tok0;
    Index tok2 = has2 ? tok2_raw : tok0;
    Index tok3 = has3 ? tok3_raw : tok0;
    loom::assume(loom::predicate::range(tok1, 0, capacity));
    loom::assume(loom::predicate::range(tok2, 0, capacity));
    loom::assume(loom::predicate::range(tok3, 0, capacity));

    Index rowblock = row / Index{128};
    loom::assume(loom::predicate::ge(rowblock, 0) && loom::predicate::lt(rowblock, row_blocks_value));
    bool leader = lane == Index{0};

    if (has1) {
      Float4 s0 = zero;
      Float4 s1 = zero;
      Float4 s2 = zero;
      Float4 s3 = zero;
      for (Index b = Index{0}; b < blocks; b = b + Index{1}) {
        loom::assume(loom::predicate::ge(b, 0) && loom::predicate::lt(b, blocks_value));
        Index within = lane * Index{4};
        Index channel = b * Index{128} + within;
        loom::assume(loom::predicate::range(channel, 0, last_channel));

        F8x4 wv = loom::vector::load<F8x4>(
            wview, loom::type::indices{row, channel});
        Float4 wf = loom::convert<Float4>(wv);
        auto wsb = loom::view::load(wsview, rowblock, b);
        float ws = static_cast<float>(wsb);

        F8x4 xv0 = loom::vector::load<F8x4>(
            xview, loom::type::indices{tok0, channel});
        Float4 xf0 = loom::convert<Float4>(xv0);
        Float4 prod0 = xf0 * wf;
        float xs0 = loom::view::load(xsview, tok0, b);
        float factor0 = xs0 * ws;
        Float4 fv0 = factor0;
        Float4 scaled0 = prod0 * fv0;
        s0 = s0 + scaled0;

        F8x4 xv1 = loom::vector::load<F8x4>(
            xview, loom::type::indices{tok1, channel});
        Float4 xf1 = loom::convert<Float4>(xv1);
        Float4 prod1 = xf1 * wf;
        float xs1 = loom::view::load(xsview, tok1, b);
        float factor1 = xs1 * ws;
        Float4 fv1 = factor1;
        Float4 scaled1 = prod1 * fv1;
        s1 = s1 + scaled1;

        if (has2) {
          F8x4 xv2 = loom::vector::load<F8x4>(
              xview, loom::type::indices{tok2, channel});
          Float4 xf2 = loom::convert<Float4>(xv2);
          Float4 prod2 = xf2 * wf;
          float xs2 = loom::view::load(xsview, tok2, b);
          float factor2 = xs2 * ws;
          Float4 fv2 = factor2;
          Float4 scaled2 = prod2 * fv2;
          s2 = s2 + scaled2;
        }
        if (has3) {
          F8x4 xv3 = loom::vector::load<F8x4>(
              xview, loom::type::indices{tok3, channel});
          Float4 xf3 = loom::convert<Float4>(xv3);
          Float4 prod3 = xf3 * wf;
          float xs3 = loom::view::load(xsview, tok3, b);
          float factor3 = xs3 * ws;
          Float4 fv3 = factor3;
          Float4 scaled3 = prod3 * fv3;
          s3 = s3 + scaled3;
        }
      }

      float p0 = loom::vector::reduce::addf(s0, 0.0f);
      float r0 = loom::kernel::subgroup::reduce::addf(p0);
      if (leader) {
        loom::view::store(static_cast<std::bfloat16_t>(r0), oview, tok0, row);
      }
      float p1 = loom::vector::reduce::addf(s1, 0.0f);
      float r1 = loom::kernel::subgroup::reduce::addf(p1);
      if (leader) {
        loom::view::store(static_cast<std::bfloat16_t>(r1), oview, tok1, row);
      }
      if (has2) {
        float p2 = loom::vector::reduce::addf(s2, 0.0f);
        float r2 = loom::kernel::subgroup::reduce::addf(p2);
        if (leader) {
          loom::view::store(static_cast<std::bfloat16_t>(r2), oview, tok2,
                            row);
        }
      }
      if (has3) {
        float p3 = loom::vector::reduce::addf(s3, 0.0f);
        float r3 = loom::kernel::subgroup::reduce::addf(p3);
        if (leader) {
          loom::view::store(static_cast<std::bfloat16_t>(r3), oview, tok3,
                            row);
        }
      }
    } else {
      Float4 s0 = zero;
      for (Index b = Index{0}; b < blocks; b = b + Index{1}) {
        loom::assume(loom::predicate::ge(b, 0) && loom::predicate::lt(b, blocks_value));
        Index within = lane * Index{4};
        Index channel = b * Index{128} + within;
        loom::assume(loom::predicate::range(channel, 0, last_channel));
        F8x4 wv = loom::vector::load<F8x4>(
            wview, loom::type::indices{row, channel});
        Float4 wf = loom::convert<Float4>(wv);
        auto wsb = loom::view::load(wsview, rowblock, b);
        float ws = static_cast<float>(wsb);
        F8x4 xv0 = loom::vector::load<F8x4>(
            xview, loom::type::indices{tok0, channel});
        Float4 xf0 = loom::convert<Float4>(xv0);
        Float4 prod0 = xf0 * wf;
        float xs0 = loom::view::load(xsview, tok0, b);
        float factor0 = xs0 * ws;
        Float4 fv0 = factor0;
        Float4 scaled0 = prod0 * fv0;
        s0 = s0 + scaled0;
      }
      float p0 = loom::vector::reduce::addf(s0, 0.0f);
      float r0 = loom::kernel::subgroup::reduce::addf(p0);
      if (leader) {
        loom::view::store(static_cast<std::bfloat16_t>(r0), oview, tok0, row);
      }
    }
  }
}

[[loom::kernel(configure_dense_fp8<12288>),
  loom::symbol("qwen_coder_fp8_in_proj_qkvz")]]
void qwen_fp8_in_proj_qkvz(
    loom::type::buffer<int> epoch,
    loom::type::buffer<const loom::type::float8_e4m3fn_t> codes,
    loom::type::buffer<const float> xscales,
    loom::type::buffer<const loom::type::float8_e4m3fn_t> weight,
    loom::type::buffer<const std::bfloat16_t> wscales,
    loom::type::buffer<std::bfloat16_t> output)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  dense_fp8_projection<12288, 2048, 16, 96>(
      epoch, codes, xscales, weight, wscales, output);
}

[[loom::kernel(configure_dense_fp8<2048>),
  loom::symbol("qwen_coder_fp8_linear_4096_2048")]]
void qwen_fp8_linear_4096_2048(
    loom::type::buffer<int> epoch,
    loom::type::buffer<const loom::type::float8_e4m3fn_t> codes,
    loom::type::buffer<const float> xscales,
    loom::type::buffer<const loom::type::float8_e4m3fn_t> weight,
    loom::type::buffer<const std::bfloat16_t> wscales,
    loom::type::buffer<std::bfloat16_t> output)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  dense_fp8_projection<2048, 4096, 32, 16>(
      epoch, codes, xscales, weight, wscales, output);
}

[[loom::kernel(configure_dense_fp8<8192>),
  loom::symbol("qwen_coder_fp8_attn_q")]]
void qwen_fp8_attn_q(
    loom::type::buffer<int> epoch,
    loom::type::buffer<const loom::type::float8_e4m3fn_t> codes,
    loom::type::buffer<const float> xscales,
    loom::type::buffer<const loom::type::float8_e4m3fn_t> weight,
    loom::type::buffer<const std::bfloat16_t> wscales,
    loom::type::buffer<std::bfloat16_t> output)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  dense_fp8_projection<8192, 2048, 16, 64>(
      epoch, codes, xscales, weight, wscales, output);
}

[[loom::kernel(configure_dense_fp8<512>),
  loom::symbol("qwen_coder_fp8_linear_2048_512")]]
void qwen_fp8_linear_2048_512(
    loom::type::buffer<int> epoch,
    loom::type::buffer<const loom::type::float8_e4m3fn_t> codes,
    loom::type::buffer<const float> xscales,
    loom::type::buffer<const loom::type::float8_e4m3fn_t> weight,
    loom::type::buffer<const std::bfloat16_t> wscales,
    loom::type::buffer<std::bfloat16_t> output)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  dense_fp8_projection<512, 2048, 16, 4>(
      epoch, codes, xscales, weight, wscales, output);
}

[[loom::kernel(configure_dense_fp8<2048>),
  loom::symbol("qwen_coder_fp8_linear_512_2048")]]
void qwen_fp8_linear_512_2048(
    loom::type::buffer<int> epoch,
    loom::type::buffer<const loom::type::float8_e4m3fn_t> codes,
    loom::type::buffer<const float> xscales,
    loom::type::buffer<const loom::type::float8_e4m3fn_t> weight,
    loom::type::buffer<const std::bfloat16_t> wscales,
    loom::type::buffer<std::bfloat16_t> output)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  dense_fp8_projection<2048, 512, 4, 16>(
      epoch, codes, xscales, weight, wscales, output);
}

// --- BF16 projections ----------------------------------------------------

static loom::kernel::configuration configure_bf16_in_proj_ba(Index active_tokens) {
  auto capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(active_tokens, 0, capacity));
  Index total = active_tokens * Index{64};
  Index workers = qwen_workgroup_count(total, Index{8});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {256u, 1u, 1u}};
}

[[loom::kernel(configure_bf16_in_proj_ba),
  loom::symbol("qwen_coder_bf16_in_proj_ba")]]
void qwen_bf16_in_proj_ba(
    loom::type::buffer<int> epoch,
    loom::type::buffer<const std::bfloat16_t> input,
    loom::type::buffer<const std::bfloat16_t> weight,
    loom::type::buffer<std::bfloat16_t> output)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  auto capacity = flash_next_token_count;
  auto header = loom::buffer::view<3>(epoch, {});
  int header_word = loom::view::load(header, Index{0});
  Index rows = loom::index::cast(header_word);
  loom::assume(loom::predicate::range(rows, 0, capacity));
  Index total = rows * Index{64};
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index wave = static_cast<Index>(loom::kernel::subgroup::id());
  loom::assume(loom::predicate::range(wave, 0, 7));
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  loom::assume(loom::predicate::range(lane, 0, 31));
  Index global = worker * Index{8} + wave;
  Index stride = workers * Index{8};

  auto xview = loom::buffer::view<loom::type::dynamic, 2048>(
      input, loom::type::indices{capacity});
  auto wview = loom::buffer::view<64, 2048>(weight, {});
  auto oview = loom::buffer::view<loom::type::dynamic, 64>(
      output, loom::type::indices{capacity});
  Float4 zero = Float4{0.0f, 0.0f, 0.0f, 0.0f};

  for (Index task = global; task < total; task = task + stride) {
    Index current = task;
    loom::assume(loom::predicate::range(current, 0, total));
    Index tok = current / Index{64};
    loom::assume(loom::predicate::ge(tok, 0) && loom::predicate::lt(tok, capacity));
    Index row = current % Index{64};
    loom::assume(loom::predicate::ge(row, 0) && loom::predicate::lt(row, Index{64}));
    Float4 sum = zero;
    for (Index b = Index{0}; b < Index{16}; b = b + Index{1}) {
      loom::assume(loom::predicate::ge(b, 0) && loom::predicate::lt(b, Index{16}));
      Index within = lane * Index{4};
      Index channel = b * Index{128} + within;
      loom::assume(loom::predicate::range(channel, 0, 2044));
      BFloat4 xv = loom::vector::load<BFloat4>(
          xview, loom::type::indices{tok, channel});
      BFloat4 wv = loom::vector::load<BFloat4>(
          wview, loom::type::indices{row, channel});
      Float4 xf = loom::convert<Float4>(xv);
      Float4 wf = loom::convert<Float4>(wv);
      Float4 prod = xf * wf;
      sum = sum + prod;
    }
    float partial = loom::vector::reduce::addf(sum, 0.0f);
    float reduced = loom::kernel::subgroup::reduce::addf(partial);
    if (lane == Index{0}) {
      loom::view::store(static_cast<std::bfloat16_t>(reduced), oview, tok,
                        row);
    }
  }
}

[[loom::kernel, loom::workgroup_count(1024, 1, 1),
  loom::workgroup_size(256, 1, 1),
  loom::symbol("qwen_coder_bf16_lm_head")]]
void qwen_bf16_lm_head(loom::type::buffer<int> epoch,
                       loom::type::buffer<const std::bfloat16_t> input,
                       loom::type::buffer<const std::bfloat16_t> weight,
                       loom::type::buffer<std::bfloat16_t> output)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  auto capacity = flash_next_span_capacity;
  auto header = loom::buffer::view<3>(epoch, {});
  int header_word = loom::view::load(header, Index{2});
  Index rows = loom::index::cast(header_word);
  loom::assume(loom::predicate::range(rows, 0, capacity));
  Index total = rows * Index{151936};
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index wave = static_cast<Index>(loom::kernel::subgroup::id());
  loom::assume(loom::predicate::range(wave, 0, 7));
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  loom::assume(loom::predicate::range(lane, 0, 31));
  Index global = worker * Index{8} + wave;
  Index stride = workers * Index{8};

  auto xview = loom::buffer::view<loom::type::dynamic, 2048>(
      input, loom::type::indices{capacity});
  auto wview = loom::buffer::view<151936, 2048>(weight, {});
  auto oview = loom::buffer::view<loom::type::dynamic, 151936>(
      output, loom::type::indices{capacity});
  Float4 zero = Float4{0.0f, 0.0f, 0.0f, 0.0f};

  for (Index task = global; task < total; task = task + stride) {
    Index current = task;
    loom::assume(loom::predicate::range(current, 0, total));
    Index tok = current / Index{151936};
    loom::assume(loom::predicate::ge(tok, 0) && loom::predicate::lt(tok, capacity));
    Index row = current % Index{151936};
    loom::assume(loom::predicate::ge(row, 0) && loom::predicate::lt(row, Index{151936}));
    Float4 sum = zero;
    for (Index b = Index{0}; b < Index{16}; b = b + Index{1}) {
      loom::assume(loom::predicate::ge(b, 0) && loom::predicate::lt(b, Index{16}));
      Index within = lane * Index{4};
      Index channel = b * Index{128} + within;
      loom::assume(loom::predicate::range(channel, 0, 2044));
      BFloat4 xv = loom::vector::load<BFloat4>(
          xview, loom::type::indices{tok, channel});
      BFloat4 wv = loom::vector::load<BFloat4>(
          wview, loom::type::indices{row, channel});
      Float4 xf = loom::convert<Float4>(xv);
      Float4 wf = loom::convert<Float4>(wv);
      Float4 prod = xf * wf;
      sum = sum + prod;
    }
    float partial = loom::vector::reduce::addf(sum, 0.0f);
    float reduced = loom::kernel::subgroup::reduce::addf(partial);
    if (lane == Index{0}) {
      loom::view::store(static_cast<std::bfloat16_t>(reduced), oview, tok,
                        row);
    }
  }
}

// --- Normalization and elementwise kernels -------------------------------

static loom::kernel::configuration configure_rmsnorm_2048(Index active_tokens) {
  auto capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(active_tokens, 0, capacity));
  Index workers = qwen_workgroup_count(active_tokens, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {256u, 1u, 1u}};
}

[[loom::kernel(configure_rmsnorm_2048),
  loom::symbol("qwen_coder_rmsnorm_2048")]]
void qwen_rmsnorm_2048(loom::type::buffer<int> epoch,
                       loom::type::buffer<const std::bfloat16_t> input,
                       loom::type::buffer<const float> weight,
                       loom::type::buffer<std::bfloat16_t> output) {
  auto capacity = flash_next_token_count;
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index tokens = loom::index::cast(word);
  loom::assume(loom::predicate::range(tokens, 0, capacity));
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(thread, 0, 255));

  auto inp = loom::buffer::view<loom::type::dynamic, 2048>(
      input, loom::type::indices{capacity});
  auto out = loom::buffer::view<loom::type::dynamic, 2048>(
      output, loom::type::indices{capacity});
  auto weights = loom::buffer::view<2048>(weight, {});
  float inv_width = 0.00048828125f;
  float epsilon = 9.9999999999999995e-07f;

  for (Index token = worker; token < tokens; token = token + workers) {
    loom::assume(loom::predicate::ge(token, 0) && loom::predicate::lt(token, capacity));
    float sum = 0.0f;
    for (Index ch = thread; ch < Index{2048}; ch = ch + Index{256}) {
      loom::assume(loom::predicate::ge(ch, 0) && loom::predicate::lt(ch, Index{2048}));
      auto stored = loom::view::load(inp, token, ch);
      float value = static_cast<float>(stored);
      sum = sum + value * value;
    }
    float total = loom::kernel::workgroup::reduce::addf(sum);
    float mean = total * inv_width;
    float biased = mean + epsilon;
    float inverse = loom::scalar::approximate::rsqrtf(biased);
    for (Index ch = thread; ch < Index{2048}; ch = ch + Index{256}) {
      loom::assume(loom::predicate::ge(ch, 0) && loom::predicate::lt(ch, Index{2048}));
      auto stored = loom::view::load(inp, token, ch);
      float value = static_cast<float>(stored);
      float normalized = value * inverse;
      float scale = loom::view::load(weights, ch);
      float scaled = normalized * scale;
      loom::view::store(static_cast<std::bfloat16_t>(scaled), out, token, ch);
    }
  }
}

[[loom::kernel, loom::workgroup_count(1024, 1, 1),
  loom::workgroup_size(256, 1, 1),
  loom::symbol("qwen_coder_rmsnorm_256")]]
void qwen_rmsnorm_256(loom::type::buffer<int> epoch,
                      loom::type::buffer<const std::bfloat16_t> input,
                      loom::type::buffer<const float> weight,
                      loom::type::buffer<std::bfloat16_t> output) {
  auto capacity = flash_next_token_count;
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index tokens = loom::index::cast(word);
  loom::assume(loom::predicate::range(tokens, 0, capacity));
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(thread, 0, 255));

  auto inp = loom::buffer::view<loom::type::dynamic, 256>(
      input, loom::type::indices{capacity});
  auto out = loom::buffer::view<loom::type::dynamic, 256>(
      output, loom::type::indices{capacity});
  auto weights = loom::buffer::view<256>(weight, {});
  float inv_width = 0.00390625f;
  float epsilon = 9.9999999999999995e-07f;

  for (Index token = worker; token < tokens; token = token + workers) {
    loom::assume(loom::predicate::ge(token, 0) && loom::predicate::lt(token, capacity));
    float sum = 0.0f;
    for (Index ch = thread; ch < Index{256}; ch = ch + Index{256}) {
      loom::assume(loom::predicate::ge(ch, 0) && loom::predicate::lt(ch, Index{256}));
      auto stored = loom::view::load(inp, token, ch);
      float value = static_cast<float>(stored);
      sum = sum + value * value;
    }
    float total = loom::kernel::workgroup::reduce::addf(sum);
    float mean = total * inv_width;
    float biased = mean + epsilon;
    float inverse = loom::scalar::approximate::rsqrtf(biased);
    for (Index ch = thread; ch < Index{256}; ch = ch + Index{256}) {
      loom::assume(loom::predicate::ge(ch, 0) && loom::predicate::lt(ch, Index{256}));
      auto stored = loom::view::load(inp, token, ch);
      float value = static_cast<float>(stored);
      float normalized = value * inverse;
      float scale = loom::view::load(weights, ch);
      float scaled = normalized * scale;
      loom::view::store(static_cast<std::bfloat16_t>(scaled), out, token, ch);
    }
  }
}

static loom::kernel::configuration configure_add_2048(Index active_tokens) {
  auto capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(active_tokens, 0, capacity));
  Index total = active_tokens * Index{2048};
  Index workers = qwen_workgroup_count(total, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {256u, 1u, 1u}};
}

[[loom::kernel(configure_add_2048),
  loom::symbol("qwen_coder_add_2048")]]
void qwen_add_2048(loom::type::buffer<int> epoch,
                   loom::type::buffer<std::bfloat16_t> a,
                   loom::type::buffer<const std::bfloat16_t> b) {
  auto capacity = flash_next_token_count;
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index tokens = loom::index::cast(word);
  loom::assume(loom::predicate::range(tokens, 0, capacity));
  Index total = tokens * Index{2048};
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  Index start = worker * Index{256} + thread;
  Index stride = workers * Index{256};

  auto av = loom::buffer::view<loom::type::dynamic, 2048>(
      a, loom::type::indices{capacity});
  auto bv = loom::buffer::view<loom::type::dynamic, 2048>(
      b, loom::type::indices{capacity});
  for (Index i = start; i < total; i = i + stride) {
    Index current = i;
    loom::assume(loom::predicate::range(current, 0, total));
    Index tok = current / Index{2048};
    loom::assume(loom::predicate::ge(tok, 0) && loom::predicate::lt(tok, capacity));
    Index ch = current % Index{2048};
    loom::assume(loom::predicate::ge(ch, 0) && loom::predicate::lt(ch, Index{2048}));
    auto va = loom::view::load(av, tok, ch);
    auto vb = loom::view::load(bv, tok, ch);
    float sum = static_cast<float>(va) + static_cast<float>(vb);
    loom::view::store(static_cast<std::bfloat16_t>(sum), av, tok, ch);
  }
}

static loom::kernel::configuration configure_embedding(Index active_tokens) {
  auto capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(active_tokens, 0, capacity));
  Index workers = qwen_workgroup_count(active_tokens, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {256u, 1u, 1u}};
}

[[loom::kernel(configure_embedding), loom::symbol("qwen_coder_embedding")]]
void qwen_embedding(loom::type::buffer<int> epoch,
                    loom::type::buffer<const int> tokens,
                    loom::type::buffer<const std::bfloat16_t> weight,
                    loom::type::buffer<std::bfloat16_t> output) {
  auto capacity = flash_next_token_count;
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index live = loom::index::cast(word);
  loom::assume(loom::predicate::range(live, 0, capacity));
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(thread, 0, 255));

  auto token_view = loom::buffer::view<loom::type::dynamic>(
      tokens, loom::type::indices{capacity});
  auto table = loom::buffer::view<151936, 2048>(weight, {});
  auto out = loom::buffer::view<loom::type::dynamic, 2048>(
      output, loom::type::indices{capacity});
  for (Index token = worker; token < live; token = token + workers) {
    loom::assume(loom::predicate::ge(token, 0) && loom::predicate::lt(token, capacity));
    int id_word = loom::view::load(token_view, token);
    Index id = loom::index::cast(id_word);
    loom::assume(loom::predicate::ge(id, 0));
    loom::assume(loom::predicate::ge(id, 0) && loom::predicate::lt(id, 151936));
    Index chan0 = thread * Index{8};
    loom::assume(loom::predicate::range(chan0, 0, 2040));
    BFloat8 values = loom::vector::load<BFloat8>(
        table, loom::type::indices{id, chan0});
    loom::vector::store(values, out, loom::type::indices{token, chan0});
  }
}

[[loom::kernel, loom::workgroup_count(1024, 1, 1),
  loom::workgroup_size(256, 1, 1),
  loom::symbol("qwen_coder_swiglu_512")]]
void qwen_swiglu_512(loom::type::buffer<int> epoch,
                     loom::type::buffer<const std::bfloat16_t> gate,
                     loom::type::buffer<const std::bfloat16_t> up,
                     loom::type::buffer<std::bfloat16_t> output) {
  auto capacity = flash_next_token_count;
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index tokens = loom::index::cast(word);
  loom::assume(loom::predicate::range(tokens, 0, capacity));
  Index total = tokens * Index{512};
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  Index start = worker * Index{256} + thread;
  Index stride = workers * Index{256};

  auto gv = loom::buffer::view<loom::type::dynamic, 512>(
      gate, loom::type::indices{capacity});
  auto uv = loom::buffer::view<loom::type::dynamic, 512>(
      up, loom::type::indices{capacity});
  auto ov = loom::buffer::view<loom::type::dynamic, 512>(
      output, loom::type::indices{capacity});
  for (Index i = start; i < total; i = i + stride) {
    Index current = i;
    loom::assume(loom::predicate::range(current, 0, total));
    Index tok = current / Index{512};
    loom::assume(loom::predicate::ge(tok, 0) && loom::predicate::lt(tok, capacity));
    Index ch = current % Index{512};
    loom::assume(loom::predicate::ge(ch, 0) && loom::predicate::lt(ch, Index{512}));
    auto g0 = loom::view::load(gv, tok, ch);
    auto u0 = loom::view::load(uv, tok, ch);
    float g = static_cast<float>(g0);
    float u = static_cast<float>(u0);
    float ng = -g;
    float ex = loom::scalar::approximate::expf(ng);
    float den = 1.0f + ex;
    float silu = g / den;
    float prod = silu * u;
    loom::view::store(static_cast<std::bfloat16_t>(prod), ov, tok, ch);
  }
}

// --- Fused normalization/quantization ------------------------------------

static loom::kernel::configuration configure_rmsnorm_quantize_2048(
    Index active_tokens) {
  auto capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(active_tokens, 0, capacity));
  Index workers = qwen_workgroup_count(active_tokens, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {256u, 1u, 1u}};
}

[[loom::kernel(configure_rmsnorm_quantize_2048),
  loom::symbol("qwen_coder_rmsnorm_quantize_2048")]]
void qwen_rmsnorm_quantize_2048(
    loom::type::buffer<int> epoch,
    loom::type::buffer<const std::bfloat16_t> input,
    loom::type::buffer<const float> weight,
    loom::type::buffer<std::bfloat16_t> normed,
    loom::type::buffer<loom::type::float8_e4m3fn_t> codes,
    loom::type::buffer<float> scales) {
  auto capacity = flash_next_token_count;
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index rows = loom::index::cast(word);
  loom::assume(loom::predicate::range(rows, 0, capacity));
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(thread, 0, 255));

  auto inp = loom::buffer::view<loom::type::dynamic, 2048>(
      input, loom::type::indices{capacity});
  auto out = loom::buffer::view<loom::type::dynamic, 2048>(
      normed, loom::type::indices{capacity});
  auto code_view = loom::buffer::view<loom::type::dynamic, 2048>(
      codes, loom::type::indices{capacity});
  auto scale_view = loom::buffer::view<loom::type::dynamic, 16>(
      scales, loom::type::indices{capacity});
  auto weights = loom::buffer::view<2048>(weight, {});

  auto* norm_shared = loom::buffer::alloca<std::bfloat16_t,
                                            loom::memory_space::workgroup, 16>(
      2048u);
  auto* scratch_shared = loom::buffer::alloca<float,
                                              loom::memory_space::workgroup,
                                              16>(256u);
  auto norm_tile = loom::buffer::view<2048>(norm_shared, {});
  auto scratch = loom::buffer::view<256>(scratch_shared, {});
  float inv_width = 0.00048828125f;
  float epsilon = 9.9999999999999995e-07f;

  for (Index token = worker; token < rows; token = token + workers) {
    loom::assume(loom::predicate::ge(token, 0) && loom::predicate::lt(token, capacity));
    float sum = 0.0f;
    for (Index ch = thread; ch < Index{2048}; ch = ch + Index{256}) {
      loom::assume(loom::predicate::ge(ch, 0) && loom::predicate::lt(ch, Index{2048}));
      auto stored = loom::view::load(inp, token, ch);
      float value = static_cast<float>(stored);
      sum = sum + value * value;
    }
    float total = loom::kernel::workgroup::reduce::addf(sum);
    float mean = total * inv_width;
    float biased = mean + epsilon;
    float inverse = loom::scalar::approximate::rsqrtf(biased);
    for (Index ch = thread; ch < Index{2048}; ch = ch + Index{256}) {
      loom::assume(loom::predicate::ge(ch, 0) && loom::predicate::lt(ch, Index{2048}));
      auto stored = loom::view::load(inp, token, ch);
      float value = static_cast<float>(stored);
      float normalized = value * inverse;
      float scale = loom::view::load(weights, ch);
      float scaled = normalized * scale;
      auto packed = static_cast<std::bfloat16_t>(scaled);
      loom::view::store(packed, out, token, ch);
      loom::view::store(packed, norm_tile, ch);
    }
    loom::kernel::workgroup::barrier();
    Index block = thread / Index{16};
    Index slot = thread % Index{16};
    Index block_base = block * Index{128};
    Index slot_base = slot * Index{8};
    Index chan_base = block_base + slot_base;
    float local_max = 0.0f;
    for (Index j = Index{0}; j < Index{8}; j = j + Index{1}) {
      Index ch = chan_base + j;
      loom::assume(loom::predicate::ge(ch, 0) && loom::predicate::lt(ch, Index{2048}));
      auto v_packed = loom::view::load(norm_tile, ch);
      float v = static_cast<float>(v_packed);
      float a = loom::scalar::absf(v);
      local_max = loom::scalar::maxnumf(local_max, a);
    }
    loom::view::store(local_max, scratch, thread);
    loom::kernel::workgroup::barrier();
    if (thread < Index{16}) {
      Index base = thread * Index{16};
      float maximum = 0.0f;
      for (Index j = Index{0}; j < Index{16}; j = j + Index{1}) {
        Index idx = base + j;
        float v = loom::view::load(scratch, idx);
        maximum = loom::scalar::maxnumf(maximum, v);
      }
      bool positive = maximum > 9.9999999999999991e-11f;
      float absmax = positive ? maximum : 9.9999999999999991e-11f;
      float qscale = absmax * 0.002232142857142857f;
      loom::view::store(qscale, scratch, thread);
      loom::view::store(qscale, scale_view, token, thread);
    }
    loom::kernel::workgroup::barrier();
    float qscale_value = loom::view::load(scratch, block);
    for (Index j = Index{0}; j < Index{8}; j = j + Index{1}) {
      Index ch = chan_base + j;
      loom::assume(loom::predicate::ge(ch, 0) && loom::predicate::lt(ch, Index{2048}));
      auto v_packed = loom::view::load(norm_tile, ch);
      float v = static_cast<float>(v_packed);
      float scaled_q = v / qscale_value;
      float hi = 448.0f;
      float lo = -448.0f;
      float clamped_hi = scaled_q > hi ? hi : scaled_q;
      float clamped = scaled_q < lo ? lo : clamped_hi;
      auto code = static_cast<loom::type::float8_e4m3fn_t>(clamped);
      loom::view::store(code, code_view, token, ch);
    }
    loom::kernel::workgroup::barrier();
  }
}

// --- Fused SwiGLU/quantization -------------------------------------------

static loom::kernel::configuration configure_swiglu_quantize_512(
    Index active_tokens) {
  auto capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(active_tokens, 0, capacity));
  Index workers = qwen_workgroup_count(active_tokens, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {128u, 1u, 1u}};
}

[[loom::kernel(configure_swiglu_quantize_512),
  loom::symbol("qwen_coder_swiglu_quantize_512")]]
void qwen_swiglu_quantize_512(
    loom::type::buffer<int> epoch,
    loom::type::buffer<const std::bfloat16_t> gate,
    loom::type::buffer<const std::bfloat16_t> up,
    loom::type::buffer<loom::type::float8_e4m3fn_t> codes,
    loom::type::buffer<float> scales) {
  auto capacity = flash_next_token_count;
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index tokens = loom::index::cast(word);
  loom::assume(loom::predicate::range(tokens, 0, capacity));
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(thread, 0, 127));
  Index channel = thread * Index{4};
  loom::assume(loom::predicate::ge(channel, 0) && loom::predicate::lt(channel, Index{512}));
  Index block = thread / Index{32};

  auto gv = loom::buffer::view<loom::type::dynamic, 512>(
      gate, loom::type::indices{capacity});
  auto uv = loom::buffer::view<loom::type::dynamic, 512>(
      up, loom::type::indices{capacity});
  auto code_view = loom::buffer::view<loom::type::dynamic, 512>(
      codes, loom::type::indices{capacity});
  auto scale_view = loom::buffer::view<loom::type::dynamic, 4>(
      scales, loom::type::indices{capacity});
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());

  for (Index token = worker; token < tokens; token = token + workers) {
    loom::assume(loom::predicate::ge(token, 0) && loom::predicate::lt(token, capacity));
    BFloat4 g0 = loom::vector::load<BFloat4>(
        gv, loom::type::indices{token, channel});
    BFloat4 u0 = loom::vector::load<BFloat4>(
        uv, loom::type::indices{token, channel});
    Float4 g = loom::convert<Float4>(g0);
    Float4 u = loom::convert<Float4>(u0);
    Float4 ng = -g;
    Float4 ex = loom::vector::approximate::expf(ng);
    Float4 ones = Float4{1.0f, 1.0f, 1.0f, 1.0f};
    Float4 den = ones + ex;
    Float4 silu = g / den;
    Float4 prod = silu * u;
    BFloat4 packed = loom::convert<BFloat4>(prod);
    Float4 rounded = loom::convert<Float4>(packed);
    Float4 abs = loom::vector::absf(rounded);
    float local_max = loom::vector::reduce::maxnumf(abs, 0.0f);
    float maximum = loom::kernel::subgroup::reduce::maxnumf(local_max);
    bool positive = maximum > 9.9999999999999991e-11f;
    float absmax = positive ? maximum : 9.9999999999999991e-11f;
    float qscale = absmax * 0.002232142857142857f;
    Float4 qscalev = qscale;
    Float4 scaled = rounded / qscalev;
    Float4 hi = Float4{448.0f, 448.0f, 448.0f, 448.0f};
    Float4 lo = Float4{-448.0f, -448.0f, -448.0f, -448.0f};
    Mask4 above = loom::vector::cmpf::ogt<Mask4>(scaled, hi);
    Float4 clamped_hi = loom::vector::select(above, hi, scaled);
    Mask4 below = loom::vector::cmpf::olt<Mask4>(scaled, lo);
    Float4 clamped = loom::vector::select(below, lo, clamped_hi);
    F8x4 codes_vec = loom::convert<F8x4>(clamped);
    loom::vector::store(codes_vec, code_view,
                        loom::type::indices{token, channel});
    if (lane == Index{0}) {
      loom::view::store(qscale, scale_view, token, block);
    }
  }
}

// --- GDN projection layout ----------------------------------------------

static loom::kernel::configuration configure_gdn_layout(Index active_tokens) {
  auto capacity = flash_next_token_count;
  loom::assume(loom::predicate::range(active_tokens, 0, capacity));
  Index workers = qwen_workgroup_count(active_tokens, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {256u, 1u, 1u}};
}

[[loom::kernel(configure_gdn_layout),
  loom::symbol("qwen_coder_gdn_layout")]]
void qwen_gdn_layout(loom::type::buffer<int> epoch,
                     loom::type::buffer<const std::bfloat16_t> qkvz,
                     loom::type::buffer<const std::bfloat16_t> ba,
                     loom::type::buffer<std::bfloat16_t> qkv,
                     loom::type::buffer<std::bfloat16_t> z,
                     loom::type::buffer<float> alpha,
                     loom::type::buffer<float> beta) {
  auto capacity = flash_next_token_count;
  auto header = loom::buffer::view<3>(epoch, {});
  int word = loom::view::load(header, Index{0});
  Index tokens = loom::index::cast(word);
  loom::assume(loom::predicate::range(tokens, 0, capacity));
  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(thread, 0, 255));

  auto raw = loom::buffer::view<loom::type::dynamic, 12288>(
      qkvz, loom::type::indices{capacity});
  auto ba_raw = loom::buffer::view<loom::type::dynamic, 64>(
      ba, loom::type::indices{capacity});
  auto qkv_out = loom::buffer::view<loom::type::dynamic, 8192>(
      qkv, loom::type::indices{capacity});
  auto z_out = loom::buffer::view<loom::type::dynamic, 4096>(
      z, loom::type::indices{capacity});
  auto alpha_out = loom::buffer::view<loom::type::dynamic, 32>(
      alpha, loom::type::indices{capacity});
  auto beta_out = loom::buffer::view<loom::type::dynamic, 32>(
      beta, loom::type::indices{capacity});

  for (Index token = worker; token < tokens; token = token + workers) {
    loom::assume(loom::predicate::ge(token, 0) && loom::predicate::lt(token, capacity));
    // Q: 16 x 128
    for (Index qidx = thread; qidx < Index{2048}; qidx = qidx + Index{256}) {
      Index q = qidx;
      loom::assume(loom::predicate::range(q, 0, Index{2048}));
      Index head = q / Index{128};
      Index off = q % Index{128};
      Index src = head * Index{768} + off;
      loom::assume(loom::predicate::ge(src, 0) && loom::predicate::lt(src, Index{12288}));
      auto val = loom::view::load(raw, token, src);
      loom::view::store(val, qkv_out, token, qidx);
    }
    // K: 16 x 128
    for (Index kidx = thread; kidx < Index{2048}; kidx = kidx + Index{256}) {
      Index k = kidx;
      loom::assume(loom::predicate::range(k, 0, Index{2048}));
      Index head = k / Index{128};
      Index off = k % Index{128};
      Index src0 = head * Index{768} + Index{128};
      Index src = src0 + off;
      loom::assume(loom::predicate::ge(src, 0) && loom::predicate::lt(src, Index{12288}));
      Index dst = kidx + Index{2048};
      loom::assume(loom::predicate::ge(dst, 0) && loom::predicate::lt(dst, Index{8192}));
      auto val = loom::view::load(raw, token, src);
      loom::view::store(val, qkv_out, token, dst);
    }
    // V: 16 x 256
    for (Index vidx = thread; vidx < Index{4096}; vidx = vidx + Index{256}) {
      Index v = vidx;
      loom::assume(loom::predicate::range(v, 0, Index{4096}));
      Index head = v / Index{256};
      Index off = v % Index{256};
      Index src0 = head * Index{768} + Index{256};
      Index src = src0 + off;
      loom::assume(loom::predicate::ge(src, 0) && loom::predicate::lt(src, Index{12288}));
      Index dst = vidx + Index{4096};
      loom::assume(loom::predicate::ge(dst, 0) && loom::predicate::lt(dst, Index{8192}));
      auto val = loom::view::load(raw, token, src);
      loom::view::store(val, qkv_out, token, dst);
    }
    // Z: 16 x 256
    for (Index zidx = thread; zidx < Index{4096}; zidx = zidx + Index{256}) {
      Index zz = zidx;
      loom::assume(loom::predicate::range(zz, 0, Index{4096}));
      Index head = zz / Index{256};
      Index off = zz % Index{256};
      Index src0 = head * Index{768} + Index{512};
      Index src = src0 + off;
      loom::assume(loom::predicate::ge(src, 0) && loom::predicate::lt(src, Index{12288}));
      auto val = loom::view::load(raw, token, src);
      loom::view::store(val, z_out, token, zidx);
    }
    // b/a layout: 16 groups of [b0, b1, a0, a1].
    for (Index bidx = thread; bidx < Index{64}; bidx = bidx + Index{256}) {
      Index b = bidx;
      loom::assume(loom::predicate::range(b, 0, Index{64}));
      Index group = b / Index{4};
      Index pos = b % Index{4};
      auto stored = loom::view::load(ba_raw, token, bidx);
      float value = static_cast<float>(stored);
      bool is_b = loom::index::ult(pos, Index{2});
      if (is_b) {
        Index slot = group * Index{2} + pos;
        loom::assume(loom::predicate::ge(slot, 0) && loom::predicate::lt(slot, Index{32}));
        loom::view::store(value, beta_out, token, slot);
      } else {
        Index low = pos - Index{2};
        Index slot = group * Index{2} + low;
        loom::assume(loom::predicate::ge(slot, 0) && loom::predicate::lt(slot, Index{32}));
        loom::view::store(value, alpha_out, token, slot);
      }
    }
  }
}
