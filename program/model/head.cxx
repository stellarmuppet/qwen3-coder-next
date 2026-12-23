// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Output-row selection, BF16 vocabulary projection, and sampling.

#include "model.h"

#include <loomcxx/buffer.h>
#include <loomcxx/kernel.h>
#include <loomcxx/target.h>
#include <loomcxx/vector.h>
#include <loomcxx/view.h>

#include <stdfloat>

using BFloat8 = std::bfloat16_t __attribute__((ext_vector_type(8)));

LOOM_TEMPLATE_DECL("sampling.categorical_excluding")
int sampling_categorical_excluding(bool bf16_storage, Index columns,
                                   loom::type::buffer<unsigned char> logits,
                                   Offset logits_origin, int excluded_id,
                                   float temperature, float top_p, int top_k,
                                   long long seed, long long position);

static loom::kernel::configuration configure_select_rows(Index active_outputs) {
  auto span_cap = flash_next_span_capacity;
  loom::assume(loom::predicate::range(active_outputs, 0, span_cap));
  auto capped = loom::index::min(active_outputs, Index{256});
  auto workers = loom::index::max(capped, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {256u, 1u, 1u}};
}

// Select the requested final output rows and gather their normalized hidden
// vectors into contiguous rows.
[[loom::kernel(configure_select_rows),
  loom::symbol("qwen_coder_select_rows")]]
void qwen_select_rows(loom::type::buffer<int> epoch,
                      loom::type::buffer<const std::bfloat16_t> input,
                      loom::type::buffer<std::bfloat16_t> selected) {
  auto origin = Offset{0};
  auto capacity = flash_next_token_count;
  auto span_cap = flash_next_span_capacity;
  auto packet_cap = qwen38_packet_capacity;
  auto header = loom::buffer::view<3>(epoch, {});
  auto output_word = loom::view::load(header, Index{2});
  Index outputs = loom::index::cast(output_word);
  loom::assume(loom::predicate::range(outputs, 0, span_cap));

  // Selection records follow the packet header in the epoch document.
  auto selection_origin_i = packet_cap * Index{24} + Index{12};
  auto selection_origin = loom::offset::cast(selection_origin_i);
  auto selections = loom::buffer::view<loom::type::dynamic>(
      epoch, selection_origin, loom::type::indices{packet_cap});
  auto inp =
      loom::buffer::view<loom::type::dynamic, 2048>(input, loom::type::indices{capacity});
  auto out =
      loom::buffer::view<loom::type::dynamic, 2048>(selected, loom::type::indices{span_cap});

  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  loom::assume(loom::predicate::range(thread, 0, 255));
  Index chan0 = thread * Index{8};
  loom::assume(loom::predicate::range(chan0, 0, 2040));

  auto last_span = span_cap - Index{1};
  auto last_tok = capacity - Index{1};
  auto last_packet = packet_cap - Index{1};
  for (Index row = worker; row < outputs; row = row + workers) {
    loom::assume(loom::predicate::range(row, 0, last_span));
    loom::assume(loom::predicate::range(row, 0, last_packet));
    auto tok_word = loom::view::load(selections, row);
    Index tok = loom::index::cast(tok_word);
    loom::assume(loom::predicate::range(tok, 0, last_tok));
    BFloat8 vals = loom::vector::load<BFloat8>(
        inp, loom::type::indices{tok, chan0});
    loom::vector::store(vals, out, loom::type::indices{row, chan0});
  }
}

static loom::kernel::configuration configure_sample(Index active_outputs) {
  auto span_cap = flash_next_span_capacity;
  loom::assume(loom::predicate::range(active_outputs, 0, span_cap));
  auto capped = loom::index::min(active_outputs, Index{256});
  auto workers = loom::index::max(capped, Index{1});
  return {{loom::index::cast<unsigned>(workers), 1u, 1u}, {256u, 1u, 1u}};
}

// One 256-thread workgroup owns each selected vocabulary row.
[[loom::kernel(configure_sample), loom::symbol("qwen_coder_sample")]]
void qwen_sample(loom::type::buffer<int> epoch,
                 loom::type::buffer<unsigned char> logits,
                 loom::type::buffer<int> output)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  auto origin = Offset{0};
  auto span_cap = flash_next_span_capacity;
  auto packet_cap = qwen38_packet_capacity;
  auto header = loom::buffer::view<3>(epoch, {});
  auto output_word = loom::view::load(header, Index{2});
  Index outputs = loom::index::cast(output_word);
  loom::assume(loom::predicate::range(outputs, 0, span_cap));

  Index worker = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index workers = static_cast<Index>(loom::kernel::workgroup::count.x);

  auto identity_origin_i = packet_cap * Index{100} + Index{32};
  auto identity_origin = loom::offset::cast(identity_origin_i);
  auto policy_origin_base_i = packet_cap * Index{76} + Index{32};
  auto policy_origin_base = loom::offset::cast(policy_origin_base_i);
  auto identities = loom::buffer::view<loom::type::dynamic, 2>(
      epoch, identity_origin, loom::type::indices{packet_cap});
  auto out_view =
      loom::buffer::view<loom::type::dynamic>(output, origin, loom::type::indices{span_cap});

  auto last_span = span_cap - Index{1};
  auto last_packet = packet_cap - Index{1};
  for (Index row = worker; row < outputs; row = row + workers) {
    loom::assume(loom::predicate::range(row, 0, last_span));
    auto owner_word = loom::view::load(identities, row, Index{0});
    auto position_word = loom::view::load(identities, row, Index{1});
    Index owner = loom::index::cast(owner_word);
    loom::assume(loom::predicate::range(owner, 0, last_packet));
    long long position = static_cast<unsigned int>(position_word);
    auto policy_origin = policy_origin_base + loom::index::scale(owner, Offset{24});
    auto epoch_floats = loom::buffer::cast<float>(epoch);
    auto floats = loom::buffer::view<6>(epoch_floats, policy_origin, {});
    auto words = loom::buffer::view<6>(epoch, policy_origin, {});
    float temperature = loom::view::load(floats, Index{0});
    float top_p = loom::view::load(floats, Index{1});
    int top_k = loom::view::load(words, Index{2});
    int flags = loom::view::load(words, Index{3});
    auto seed_origin = policy_origin + Offset{16};
    auto seeds = loom::buffer::view<1>(epoch, seed_origin, {});
    long long seed = loom::view::load(seeds, Index{0});
    bool disabled = (flags & 2) != 0;
    int excluded = disabled ? 151657 : -1;
    auto logit_origin = loom::index::scale(row, Offset{303872});
    int selected = sampling_categorical_excluding(
        true, Index{151936}, logits, logit_origin, excluded, temperature,
        top_p, top_k, seed, position);
    Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
    if (thread == Index{0}) {
      loom::view::store(selected, out_view, row);
    }
    loom::kernel::workgroup::barrier();
  }
}
