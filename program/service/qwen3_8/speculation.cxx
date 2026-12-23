// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Model-authored proposal widths and optional program pairs for the shared text
// packet ABI. Three {verification width, proposal stage, verifier stage} I32
// records cover rounded cohorts of two, four, and eight owners.

#include "../service.h"

struct SpeculationStages {
  int width;
  int proposal;
  int verifier;
};

struct SpeculationChoice {
  int target_width;
  int neural_width;
};

[[loom::symbol("qwen38.speculation_origin")]] Offset
qwen38_speculation_origin(Bytes state);
[[loom::symbol("qwen38.proposal_level")]] int qwen38_proposal_level(int count);

[[loom::symbol("qwen38.speculation_configure")]]
void qwen38_speculation_configure(Bytes state, int ceiling, int capacity) {
  Offset origin = qwen38_speculation_origin(state);
  auto state_i32 = loom::buffer::cast<int>(state);
  auto words = loom::buffer::view<12>(state_i32, origin, {});
  int admitted = capacity < 8 ? capacity : 8;
  loom::view::store(ceiling, words, Index{9});
  loom::view::store(admitted, words, Index{10});
  loom::view::store(3, words, Index{11});
}

[[loom::symbol("qwen38.speculation_register")]]
void qwen38_speculation_register(Bytes state, Index level_value, int width,
                                 int proposal, int verifier) {
  Offset origin = qwen38_speculation_origin(state);
  auto state_i32 = loom::buffer::cast<int>(state);
  auto entries = loom::buffer::view<3, 3>(state_i32, origin, {});
  Index level = level_value;
  loom::assume(loom::predicate::range(level, 1, 3));
  Index entry = level - Index{1};
  loom::view::store(width, entries, entry, Index{0});
  loom::view::store(proposal, entries, entry, Index{1});
  loom::view::store(verifier, entries, entry, Index{2});
}

[[loom::symbol("qwen38.speculation_register_width")]]
void qwen38_speculation_register_width(Bytes state, Index level, int width) {
  qwen38_speculation_register(state, level, width, -1, -1);
}

[[loom::symbol("qwen38.speculation_choose")]]
SpeculationChoice qwen38_speculation_choose(Bytes state, Bytes plan,
                                            int first_count, int next_count,
                                            int media_count) {
  Offset origin = qwen38_speculation_origin(state);
  auto state_i32 = loom::buffer::cast<int>(state);
  auto words = loom::buffer::view<12>(state_i32, origin, {});
  auto entries = loom::buffer::view<3, 3>(state_i32, origin, {});
  int ceiling = loom::view::load(words, Index{9});
  int capacity = loom::view::load(words, Index{10});
  bool multiple = first_count > 1;
  bool bounded = first_count <= capacity;
  bool next_bounded = next_count <= first_count;
  bool text = media_count == 0;
  bool eligible = multiple && bounded && next_bounded && text;
  int target_width = 0;
  int neural_width = 0;
  int selected = 3;
  if (eligible) {
    int level = qwen38_proposal_level(first_count);
    int entry_word = level - 1;
    Index entry_value = loom::index::cast(entry_word);
    Index entry = entry_value;
    loom::assume(loom::predicate::range(entry, 0, 2));
    int candidate = loom::view::load(entries, entry, Index{0});
    bool available = candidate != 0;
    bool supported = false;
    if (available) {
      Offset bytes = loom::buffer::length(plan);
      Index length = loom::index::cast(bytes);
      Index extent = length / Index{36};
      auto plan_i32 = loom::buffer::cast<int>(plan);
      auto requests = loom::buffer::view<loom::type::dynamic, 9>(
          plan_i32, loom::type::indices{extent});
      int total = first_count + next_count;
      Index count_value = loom::index::cast(total);
      Index count = count_value;
      loom::assume(loom::predicate::range(count, 1, 16));
      loom::assume(loom::predicate::le(count, extent));
      bool valid = true;
      for (Index record = Index{0}; record < count;
           record = record + Index{1}) {
        int reserved = loom::view::load(requests, record, Index{0});
        int inputs = loom::view::load(requests, record, Index{5});
        int flags = loom::view::load(requests, record, Index{6});
        int credit = loom::view::load(requests, record, Index{7});
        bool full = reserved == ceiling;
        bool anchor = inputs <= 1;
        bool proposes = (flags & 2) != 0;
        bool credited = credit != 0;
        bool proposal = full && anchor && proposes && credited;
        bool single = reserved == 1;
        bool known = inputs == 1;
        bool selected_flag = flags == 1;
        bool uncredited = credit == 0;
        bool ordinary = single && known && selected_flag && uncredited;
        valid = valid && (proposal || ordinary);
      }
      supported = valid;
    }
    int chosen_width = supported ? candidate : 0;
    int proposal_stage = loom::view::load(entries, entry, Index{1});
    bool named_pair = proposal_stage >= 0;
    bool override_pair = supported && named_pair;
    selected = override_pair ? entry_word : 3;
    target_width = override_pair ? candidate : 0;
    neural_width = chosen_width;
  }
  loom::view::store(selected, words, Index{11});
  return {target_width, neural_width};
}

[[loom::symbol("qwen38.speculation_stages")]]
SpeculationStages qwen38_speculation_stages(Bytes state) {
  Offset origin = qwen38_speculation_origin(state);
  auto state_i32 = loom::buffer::cast<int>(state);
  auto words = loom::buffer::view<12>(state_i32, origin, {});
  auto entries = loom::buffer::view<3, 3>(state_i32, origin, {});
  int selected = loom::view::load(words, Index{11});
  bool active = selected < 3;
  int width = 0;
  int proposal = 0;
  int verifier = 0;
  if (active) {
    Index value = loom::index::cast(selected);
    Index entry = value;
    loom::assume(loom::predicate::range(entry, 0, 2));
    width = loom::view::load(entries, entry, Index{0});
    proposal = loom::view::load(entries, entry, Index{1});
    verifier = loom::view::load(entries, entry, Index{2});
  }
  return {width, proposal, verifier};
}
