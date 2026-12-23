// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Shared service-side source types and contracts used by C++ service modules.

#ifndef QWEN3_CODER_NEXT_LOOM_SERVICE_H_
#define QWEN3_CODER_NEXT_LOOM_SERVICE_H_

#include <loomcxx/buffer.h>
#include <loomcxx/index.h>
#include <loomcxx/kernel.h>
#include <loomcxx/object.h>
#include <loomcxx/predicate.h>
#include <loomcxx/scalar.h>
#include <loomcxx/template.h>
#include <loomcxx/view.h>

#include "../model/model.h"

using Index = loom::type::index;
using Offset = loom::type::offset;
using Bytes = loom::type::buffer<unsigned char>;
using ConstBytes = loom::type::buffer<const unsigned char>;

struct [[loom::import("hal", "buffer")]] HalBuffer;
using HalBufferPtr = loom::ptr<HalBuffer>;

struct EpochStages {
  int target_stage;
  int draft_stage;
  int warm_stage;
  int verify_stage;
  int continuation;
};

struct SpeculationChoice {
  int target_width;
  int neural_width;
};

struct SpanState {
  Index begin;
  Index end;
  bool fresh;
  Offset reader;
  Offset writer;
};

struct CaptureShape {
  Index capacity;
  bool compact;
};

struct CaptureStorageResult {
  Bytes storage;
  Offset origin;
  Index rows;
  bool copy;
};

struct PrepareInputResult {
  Bytes tokens;
  long long count;
  Bytes spans;
};

struct ChatBeginResult {
  Bytes fragment;
  long long state;
};

struct ChatMessageResult {
  Bytes fragment;
  long long next_state;
  Bytes plan;
  long long count;
};

struct ChatEndResult {
  Bytes fragment;
  long long next_state;
};

struct OutputNextResult {
  long long kind;
  long long begin;
  long long end;
  long long next;
};

struct CompleteTextResult {
  Bytes transcript;
  int reusable;
};

struct RenderToolResult {
  Bytes fragment;
  long long length;
};

struct ReasoningResult {
  int enabled;
  int efforts;
  int default_effort;
};

struct ImageLimitsResult {
  long long a;
  long long b;
  long long c;
  long long d;
  long long e;
};

LOOM_TEMPLATE_DECL("qwen38.epoch.stages")
EpochStages epoch_stages(Bytes state, bool mixed, int token_count,
                         int span_count);

LOOM_TEMPLATE_DECL("qwen38.epoch.target")
long long epoch_target(
    Bytes control_state, bool verify, bool mixed, int target_stage,
    int verify_stage, HalBufferPtr residual, HalBufferPtr metadata,
    HalBufferPtr origins, HalBufferPtr state, HalBufferPtr tokens,
    HalBufferPtr outputs, HalBufferPtr committed, HalBufferPtr results);

LOOM_TEMPLATE_DECL("qwen38.epoch.feedback_bank")
bool epoch_feedback_bank(Bytes state, int requested);

[[loom::readonly]] [[loom::symbol("flash_next_token_count")]] Index
read_epoch_token_count(Bytes epoch, Index capacity);

[[loom::readonly]] [[loom::symbol("flash_next_span_count")]] Index
read_epoch_span_count(Bytes epoch);

[[loom::pure]] [[loom::symbol("flash_next_span_workers")]] Index
span_worker_count(Index capacity);

[[loom::pure]] [[loom::symbol("flash_next_token_workers")]] Index
flash_next_token_workers(Index capacity, Index groups_per_token, Index units);

[[loom::pure]] [[loom::symbol("qwen38_row_workers")]] Index
qwen38_row_workers(Index capacity, Index groups_per_row, Index units);

[[loom::symbol("qwen38_row_kv_map_origin")]] Offset
qwen38_row_kv_map_origin(Bytes rows, Index row);

[[loom::symbol("qwen38_kv_position")]] Index
qwen38_kv_position(Index capacity, Bytes map, Offset origin, Index position,
                   Index pool);

[[loom::symbol("qwen38_input_position")]] int
qwen38_input_position(Index mixed, Index capacity, Bytes inputs, Index record,
                      Index lane, int linear_position);

[[loom::symbol("qwen38.speculation_choose")]] SpeculationChoice
qwen38_speculation_choose(Bytes state, Bytes plan, int first_count,
                          int next_count, int media_count);

[[loom::pure]] [[loom::symbol("flash_next_capture_shape")]] CaptureShape
capture_shape();

[[loom::readonly]] [[loom::symbol("flash_next_span_state")]] SpanState
load_span_state(Bytes epoch, Bytes rows, Index span, Offset layer_origin,
               Index capacity);

[[loom::symbol("flash_next_span_publishes")]] bool
span_publishes(Index verification, Bytes epoch, Index span);

[[loom::symbol("qwen38_input_token")]] int input_token(
    Index mixed, Index capacity, Bytes inputs, Index input);

LOOM_TEMPLATE_DECL("qwen_sparse.capture.storage")
CaptureStorageResult capture_storage(Bytes capture, Offset prefix,
                                     Offset stride);

[[loom::symbol("qwen38_packet_capacity")]] Index
packet_capacity_from_bytes(Offset bytes);

[[loom::symbol("qwen38_packet_selection_origin")]] Offset
qwen38_packet_selection_origin(Index capacity);

[[loom::symbol("qwen38_packet_eos_origin")]] Offset
qwen38_packet_eos_origin(Index capacity);

[[loom::symbol("qwen38_packet_bank_bytes")]] Offset
qwen38_packet_bank_bytes(Index capacity);

[[loom::symbol("qwen38_packet_indices_origin")]] Offset
qwen38_packet_indices_origin(Index capacity);

[[loom::symbol("qwen38_packet_policy_origin")]] Offset
qwen38_packet_policy_origin(Index capacity);

[[loom::symbol("qwen38_packet_identity_origin")]] Offset
qwen38_packet_identity_origin(Index capacity);

[[loom::symbol("qwen38_packet_bytes")]] Offset
qwen38_packet_bytes(Index capacity);

[[loom::symbol("qwen38_packet_options_origin")]] Offset
qwen38_packet_options_origin(Index capacity);

#endif  // QWEN3_CODER_NEXT_LOOM_SERVICE_H_
