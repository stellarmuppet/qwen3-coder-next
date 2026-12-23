// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen verification feedback bank geometry, count packing, and proposal fields.

#include "../../motif.h"

using Index = loom::type::index;
using Offset = loom::type::offset;
using Bytes = loom::type::buffer<unsigned char>;

[[loom::inline]]
Offset qwen38_feedback_records_origin() {
  return Offset{152};
}

// Candidates exclude the pending anchor and include every candidate presented
// to the target, regardless of rejection, EOS, or remaining output credit.
// Packing these bounded counts keeps each live result in the existing feedback
// prefix without increasing either bank's allocation or transfer extent.
[[loom::pure, loom::inline]]
int qwen38_feedback_counts(int outputs, int proposals) {
  unsigned int proposals_u = static_cast<unsigned int>(proposals);
  unsigned int shift = 16u;
  unsigned int high = proposals_u << shift;
  unsigned int outputs_u = static_cast<unsigned int>(outputs);
  unsigned int counts = outputs_u | high;
  return static_cast<int>(counts);
}

[[loom::pure, loom::inline]]
int qwen38_feedback_outputs(int counts) {
  unsigned int mask = 65535u;
  unsigned int counts_u = static_cast<unsigned int>(counts);
  unsigned int outputs = counts_u & mask;
  return static_cast<int>(outputs);
}

[[loom::pure, loom::inline]]
int qwen38_feedback_proposals(int counts) {
  unsigned int counts_u = static_cast<unsigned int>(counts);
  unsigned int shift = 16u;
  unsigned int proposals = counts_u >> shift;
  return static_cast<int>(proposals);
}

// Called once by the owner of each completed proposal step.
[[loom::inline]]
void qwen38_feedback_proposal(Bytes results, Index step_value, int tokens,
                              Index capacity) {
  loom::assume(loom::predicate::range(step_value, 0, 6));
  Index step = step_value;
  Offset origin{32};
  auto results_i32 = loom::buffer::cast<int>(results);
  auto steps = loom::buffer::view<8>(results_i32, origin, {});
  Index c1{1};
  Index slot = step + c1;
  int count = loom::index::cast<int>(slot);
  loom::view::store(tokens, steps, slot);
  loom::view::store(count, steps, Index{0});
  Offset shape_origin{148};
  auto shape = loom::buffer::view<1>(results_i32, shape_origin, {});
  int capacity_word = loom::index::cast<int>(capacity);
  loom::view::store(capacity_word, shape, Index{0});
}

// At prepared capacity, this is the second bank's fixed allocation origin.
// At the published live count, it is the owner-tag origin within that bank.
[[loom::inline]]
Offset qwen38_feedback_bank_bytes(Index capacity) {
  Offset header = qwen38_feedback_records_origin();
  Offset stride{72};
  Offset records = loom::index::scale(capacity, stride);
  return header + records;
}

[[loom::inline]]
Offset qwen38_feedback_tagged_bytes(Index capacity) {
  Offset bank = qwen38_feedback_bank_bytes(capacity);
  Offset stride{4};
  Offset tags = loom::index::scale(capacity, stride);
  return bank + tags;
}

[[loom::inline]]
Offset qwen38_feedback_bytes(Index capacity) {
  Offset first = qwen38_feedback_bank_bytes(capacity);
  Offset next = qwen38_feedback_tagged_bytes(capacity);
  return first + next;
}
