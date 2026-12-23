// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3.8 asynchronous text execution.
// Preparation supplies opaque stage IDs and retained buffer bindings. The
// runner imports enqueue proposal, target verification, feedback transfer, and
// accepted-state catch-up. Feedback banks remain immutable while private draft
// state catches up; the returned work completion does not join feedback.
// The native caller retains bindings and joins both timelines before reuse.

#include "../service.h"

struct FeedbackExtentResult {
  Offset feedback_bank_bytes;
  Offset tagged_bytes;
};

[[loom::symbol("qwen38_feedback_bank_bytes")]]
Offset feedback_bank_bytes(Index capacity);

[[loom::symbol("qwen38_feedback_tagged_bytes")]]
Offset feedback_tagged_bytes(Index capacity);

[[loom::import("runner")]] long long timestamp(HalBufferPtr target,
                                               long long offset);

[[loom::import("runner")]] long long execute_3(int stage, HalBufferPtr b0,
                                               HalBufferPtr b1,
                                               HalBufferPtr b2);

[[loom::import("runner")]] long long execute_6(
    int stage, HalBufferPtr b0, HalBufferPtr b1, HalBufferPtr b2,
    HalBufferPtr b3, HalBufferPtr b4, HalBufferPtr b5);

[[loom::import("runner")]] long long feedback(int slot, HalBufferPtr source,
                                              long long offset,
                                              long long length);

struct TextStepResult {
  long long completion;
  int next_source_position;
};

struct EpochOnceResult {
  long long completion;
  int continuation;
};

// The program is shared; all request state arrives as buffer bindings.
[[loom::symbol("text_step_v2")]]
TextStepResult text_step_v2(Bytes state, int initialize, int source_position,
                            int input_count, HalBufferPtr residual,
                            HalBufferPtr control, HalBufferPtr gdn,
                            HalBufferPtr attention, HalBufferPtr tokens,
                            HalBufferPtr progress) {
  Offset origin{0};
  auto state_i32 = loom::buffer::cast<int>(state);
  auto steps = loom::buffer::view<2>(state_i32, origin, {});
  int prefill = loom::view::load(steps, Index{0});
  int decode = loom::view::load(steps, Index{1});
  int c0 = 0;
  bool is_prefill = initialize != c0;
  int stage = is_prefill ? prefill : decode;
  long long completion =
      execute_6(stage, residual, control, gdn, attention, tokens, progress);
  int next_source_position = source_position + input_count;
  return {completion, next_source_position};
}

// Feedback slot zero holds ordinary tokens; slots one/two hold separate
// verification banks. Neither branch waits: the owner joins both timelines
// before advancing host frontiers.
static EpochOnceResult epoch_once(
    Bytes control_state, bool mixed, int token_count, int proposes,
    int verifies, int span_count, int output_count, int feedback_slot,
    HalBufferPtr residual, HalBufferPtr metadata, HalBufferPtr origins,
    HalBufferPtr state, HalBufferPtr tokens, HalBufferPtr outputs,
    HalBufferPtr carry, HalBufferPtr committed, HalBufferPtr results,
    HalBufferPtr draft_cache, HalBufferPtr draft_origins) {
  EpochStages stages =
      epoch_stages(control_state, mixed, token_count, span_count);
  int target_stage = stages.target_stage;
  int draft_stage = stages.draft_stage;
  int warm_stage = stages.warm_stage;
  int verify_stage = stages.verify_stage;
  int continuation = stages.continuation;
  int c0 = 0;
  int c2 = 2;
  long long c0_2 = 0;
  bool propose = proposes != c0;
  bool verify = epoch_feedback_bank(control_state, verifies);
  if (verify) {
    long long started = timestamp(results, c0_2);
  }
  if (propose) {
    long long proposal =
        execute_6(draft_stage, metadata, tokens, draft_origins, draft_cache,
                  carry, results);
  }
  if (verify) {
    long long target_offset = 8;
    long long target_started = timestamp(results, target_offset);
  }
  long long computed = epoch_target(
      control_state, verify, mixed, target_stage, verify_stage, residual,
      metadata, origins, state, tokens, outputs, committed, results);
  long long target;
  if (verify) {
    long long end_offset = 16;
    long long measured = timestamp(results, end_offset);
    Index capacity = loom::index::cast(span_count);
    bool tagged = feedback_slot == c2;
    Offset extent{0};
    if (tagged) {
      // Compaction may retire owners. The submitted span count bounds the
      // transfer without a device readback.
      extent = feedback_tagged_bytes(capacity);
    } else {
      extent = feedback_bank_bytes(capacity);
    }
    long long length = loom::offset::cast<long long>(extent);
    long long transferred =
        feedback(feedback_slot, results, c0_2, length);
    target = measured;
  } else {
    bool has_output = output_count != c0;
    if (has_output) {
      unsigned count_u = static_cast<unsigned>(output_count);
      long long count = static_cast<long long>(count_u);
      long long token_bytes = 4;
      long long length = count * token_bytes;
      long long transferred = feedback(c0, outputs, c0_2, length);
    }
    target = computed;
  }
  // Catch-up only mutates the private draft cache and committed carry. Target
  // feedback stays immutable and can transfer concurrently with this command.
  bool draft_enabled = warm_stage != c0;
  long long completion;
  if (draft_enabled) {
    HalBufferPtr accepted = verify ? committed : metadata;
    long long warm = execute_6(warm_stage, residual, accepted, draft_origins,
                               draft_cache, carry, tokens);
    completion = warm;
  } else {
    completion = target;
  }
  return {completion, continuation};
}

// A bounded cohort reuses retained state on the work timeline, while each
// feedback bank stays immutable on its independent transfer branch. Acceptance
// produces the next input and position entirely on device; neither call waits.
[[loom::symbol("text_epoch_v2")]]
long long text_epoch_v2(
    Bytes control_state, int token_count, int proposes, int verifies,
    int span_count, int output_count, int next_span_count, int next_token_count,
    int continuation_proposes, int first_media_count, int next_media_count,
    HalBufferPtr residual, HalBufferPtr metadata, HalBufferPtr origins,
    HalBufferPtr state, HalBufferPtr tokens, HalBufferPtr outputs,
    HalBufferPtr carry, HalBufferPtr committed, HalBufferPtr results,
    HalBufferPtr draft_cache, HalBufferPtr draft_origins,
    HalBufferPtr next_results) {
  int c0 = 0;
  int c1 = 1;
  int c2 = 2;
  int media_count = first_media_count + next_media_count;
  bool mixed = media_count != c0;
  EpochOnceResult first = epoch_once(
      control_state, mixed, token_count, proposes, verifies, span_count,
      output_count, c1, residual, metadata, origins, state, tokens, outputs,
      carry, committed, results, draft_cache, draft_origins);
  bool continues = next_span_count != c0;
  long long completion;
  if (continues) {
    long long ready = execute_3(first.continuation, metadata, tokens, results);
    EpochOnceResult next = epoch_once(
        control_state, mixed, next_token_count, continuation_proposes, c1,
        next_span_count, c0, c2, residual, metadata, origins, state, tokens,
        outputs, carry, committed, next_results, draft_cache, draft_origins);
    completion = next.completion;
  } else {
    completion = first.completion;
  }
  return completion;
}
