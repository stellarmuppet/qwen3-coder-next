// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Shared sequence and tensor motif declarations used across the model,
// service, and unit-test translation units.

#ifndef QWEN3_CODER_NEXT_LOOM_MOTIF_H_
#define QWEN3_CODER_NEXT_LOOM_MOTIF_H_

#include <loomcxx/atomic.h>
#include <loomcxx/buffer.h>
#include <loomcxx/index.h>
#include <loomcxx/kernel.h>
#include <loomcxx/predicate.h>
#include <loomcxx/scalar.h>
#include <loomcxx/target.h>
#include <loomcxx/template.h>
#include <loomcxx/vector.h>
#include <loomcxx/view.h>

// --- Shared records ------------------------------------------------------

struct ExpertRoutesExtent {
  loom::type::index records;
  loom::type::index fields;
  loom::type::offset bytes;
};

struct ExpertBankSlotResult {
  loom::type::index local;
  bool temporary;
};

struct SpanWorkersResult {
  loom::type::index row_workers;
  loom::type::index span_workers;
};

struct SpanBindingResult {
  loom::type::offset control_origin;
  loom::type::index begin;
  loom::type::index row;
};

struct RowGdnBindingResult {
  loom::type::offset read;
  loom::type::offset write;
  bool first_advance;
};

using GatedDeltaFloat32 = float __attribute__((ext_vector_type(32)));

struct GatedDeltaUpdateResult {
  GatedDeltaFloat32 next;
  float output;
};

struct GatedDeltaFactorResult {
  GatedDeltaFloat32 updated;
  float output;
  float delta;
};

struct PhiloxResult {
  int word0;
  int word1;
  int word2;
  int word3;
};

struct NormalPairResult {
  float first;
  float second;
};

// --- Sequence motifs -----------------------------------------------------

[[loom::symbol("sequence.kv_position_64")]] loom::type::index
sequence_kv_position_64(loom::type::index logical_capacity,
                        loom::type::buffer<unsigned char> map,
                        loom::type::offset map_origin,
                        loom::type::index position,
                        loom::type::index pool_capacity);

loom::type::offset qwen38_feedback_records_origin();
[[loom::pure]] int qwen38_feedback_counts(int outputs, int proposals);
[[loom::pure]] int qwen38_feedback_outputs(int counts);
[[loom::pure]] int qwen38_feedback_proposals(int counts);
void qwen38_feedback_proposal(loom::type::buffer<unsigned char> results,
                              loom::type::index step_value, int tokens,
                              loom::type::index capacity);
loom::type::offset qwen38_feedback_bank_bytes(loom::type::index capacity);
loom::type::offset qwen38_feedback_tagged_bytes(loom::type::index capacity);
loom::type::offset qwen38_feedback_bytes(loom::type::index capacity);

int qwen38_input_token(loom::type::index mixed,
                       loom::type::index capacity_value,
                       loom::type::buffer<unsigned char> inputs,
                       loom::type::index input_value);
void qwen38_input_store_token(loom::type::index mixed,
                              loom::type::index capacity_value,
                              loom::type::buffer<unsigned char> inputs,
                              loom::type::index input_value, int id);
int qwen38_input_position(loom::type::index mixed,
                          loom::type::index capacity_value,
                          loom::type::buffer<unsigned char> inputs,
                          loom::type::index input_value,
                          loom::type::index lane, int linear_position);
loom::type::offset qwen38_input_feature(loom::type::index mixed,
                                        loom::type::index capacity_value,
                                        loom::type::buffer<unsigned char> inputs,
                                        loom::type::index input_value);

loom::type::offset qwen38_packet_selection_origin(loom::type::index capacity);
loom::type::offset qwen38_packet_options_origin(loom::type::index capacity);
loom::type::offset qwen38_packet_eos_origin(loom::type::index capacity);
loom::type::offset qwen38_packet_bank_bytes(loom::type::index capacity);
loom::type::offset qwen38_packet_indices_origin(loom::type::index capacity);
loom::type::offset qwen38_packet_policy_origin(loom::type::index capacity);
loom::type::offset qwen38_packet_identity_origin(loom::type::index capacity);
loom::type::offset qwen38_packet_sources_origin(loom::type::index capacity);
loom::type::offset qwen38_packet_bytes(loom::type::index capacity);
[[loom::symbol("qwen38_packet_capacity")]] loom::type::index packet_capacity_from_bytes(
    loom::type::offset bytes);
[[loom::pure]] loom::type::offset
qwen38_proposal_origin_bytes(loom::type::index capacity);
void qwen38_packet_compact_prefix(loom::type::index mixed,
                                  loom::type::index capacity,
                                  loom::type::buffer<unsigned char> epoch,
                                  loom::type::buffer<unsigned char> tokens);

loom::type::offset qwen38_row_kv_map_origin(
    loom::type::buffer<unsigned char> rows, loom::type::index row);
loom::type::index qwen38_kv_position(
    loom::type::index logical_capacity,
    loom::type::buffer<unsigned char> map, loom::type::offset map_origin,
    loom::type::index position, loom::type::index pool_capacity);
[[loom::readonly]] loom::type::index qwen38_span_count(
    loom::type::buffer<unsigned char> epoch);
bool qwen38_span_active(loom::type::buffer<unsigned char> epoch,
                        loom::type::index span);
loom::type::index qwen38_span_token_count(
    loom::type::buffer<unsigned char> epoch, loom::type::offset control_origin);
[[loom::pure]] loom::type::index qwen38_row_workers(
    loom::type::index capacity, loom::type::index groups_per_row,
    loom::type::index units);
[[loom::pure]] SpanWorkersResult qwen38_span_workers(
    loom::type::index token_extent, loom::type::index span_capacity,
    loom::type::index heads, loom::type::index budget);
int qwen38_span_source_position(loom::type::buffer<unsigned char> epoch,
                                loom::type::index span);
SpanBindingResult qwen38_span_binding(loom::type::buffer<unsigned char> epoch,
                                      loom::type::index span);
RowGdnBindingResult qwen38_row_gdn_binding(
    loom::type::buffer<unsigned char> epoch,
    loom::type::offset control_origin,
    loom::type::buffer<unsigned char> rows, loom::type::index row,
    loom::type::offset layer_origin);
loom::type::offset qwen38_row_kv_origin(
    loom::type::buffer<unsigned char> rows, loom::type::index row,
    loom::type::offset layer_origin);

// --- Tensor motifs -------------------------------------------------------

[[loom::pure]] ExpertBankSlotResult expert_bank_slot(
    loom::type::index physical, loom::type::index slots,
    loom::type::index split);
[[loom::pure]] ExpertRoutesExtent expert_routes_extent(
    loom::type::index capacity, loom::type::index routes_per_token,
    loom::type::index experts, loom::type::index record_rows);
void expert_routes_count(loom::type::index capacity,
                         loom::type::index tokens,
                         loom::type::index routes_per_token,
                         loom::type::index expert_count,
                         loom::type::buffer<unsigned char> ids, bool grouped,
                         loom::type::buffer<unsigned char> ranks,
                         loom::type::view<loom::type::shape<loom::type::dynamic>,
                                          int> counters);
void expert_routes_publish(
    loom::type::index capacity, loom::type::index tokens,
    loom::type::index routes_per_token, loom::type::index expert_count,
    loom::type::index record_rows, loom::type::buffer<unsigned char> ids,
    loom::type::buffer<unsigned char> ranks,
    loom::type::buffer<unsigned char> tasks, int population_word,
    int expert_word);
void expert_routes_group(loom::type::index capacity, loom::type::index tokens,
                         loom::type::index routes_per_token,
                         loom::type::index expert_count,
                         loom::type::index record_rows,
                         loom::type::buffer<unsigned char> ids,
                         loom::type::buffer<unsigned char> ranks,
                         loom::type::buffer<unsigned char> tasks);
void expert_cache_routes(
    loom::type::index capacity, loom::type::index tokens,
    loom::type::index routes_per_token, loom::type::index keys,
    loom::type::index record_rows, loom::type::index layer,
    loom::type::index layers, loom::type::index retained,
    loom::type::buffer<unsigned char> state,
    loom::type::buffer<unsigned char> ids, bool grouped,
    loom::type::buffer<unsigned char> ranks,
    loom::type::buffer<unsigned char> tasks);
void expert_cache_commit(loom::type::buffer<unsigned char> state);
void expert_cache_fill(
    loom::type::index keys, loom::type::index slots,
    loom::type::offset gate_bytes, loom::type::offset up_bytes,
    loom::type::offset down_bytes, loom::type::buffer<unsigned char> state,
    loom::type::buffer<unsigned char> src_g,
    loom::type::buffer<unsigned char> src_u,
    loom::type::buffer<unsigned char> src_d,
    loom::type::buffer<unsigned char> dst_g,
    loom::type::buffer<unsigned char> dst_u,
    loom::type::buffer<unsigned char> dst_d);
void expert_cache_fill_split(
    loom::type::index keys, loom::type::index slots,
    loom::type::offset gate_bytes, loom::type::offset up_bytes,
    loom::type::offset down_bytes, loom::type::buffer<unsigned char> state,
    loom::type::buffer<unsigned char> src_g,
    loom::type::buffer<unsigned char> src_u,
    loom::type::buffer<unsigned char> src_d,
    loom::type::buffer<unsigned char> dst_g,
    loom::type::buffer<unsigned char> dst_u,
    loom::type::buffer<unsigned char> dst_d, loom::type::index split,
    loom::type::buffer<unsigned char> spill_g,
    loom::type::buffer<unsigned char> spill_u,
    loom::type::buffer<unsigned char> spill_d);

LOOM_DEVICE LOOM_TEMPLATE_DECL("gated_delta.update_128")
GatedDeltaUpdateResult gated_delta_update_128(
    GatedDeltaFloat32 prior, GatedDeltaFloat32 query, GatedDeltaFloat32 key,
    float value, float decay, float update_gate);
LOOM_DEVICE LOOM_TEMPLATE_DECL("gated_delta.update_128.factored")
GatedDeltaFactorResult gated_delta_factor_128(
    GatedDeltaFloat32 prior, GatedDeltaFloat32 query, GatedDeltaFloat32 key,
    float value, float decay, float update_gate);
LOOM_DEVICE LOOM_TEMPLATE_DECL("gated_delta.replay_128")
GatedDeltaFloat32 gated_delta_replay_128(GatedDeltaFloat32 prior,
                                         GatedDeltaFloat32 key, float decay,
                                         float delta);

LOOM_TEMPLATE_DECL("random.philox4x32")
PhiloxResult random_philox4x32(int counter0, int counter1, int counter2,
                               int counter3, int seed0, int seed1);
LOOM_TEMPLATE_DECL("random.normal_pair")
NormalPairResult random_normal_pair(int radius_word, int angle_word);

long long sampling_key(float value, int id);

LOOM_DEVICE LOOM_TEMPLATE_DECL("sampling.cutoff")
long long sampling_cutoff(bool bf16_storage, loom::type::index columns,
                          loom::type::buffer<unsigned char> logits,
                          loom::type::offset logits_origin, int excluded_id,
                          long long minimum, long long maximum, float target,
                          bool weighted, bool drop_crossing,
                          float maximum_logit, float temperature);
LOOM_DEVICE LOOM_TEMPLATE_DECL("sampling.categorical_f32")
int sampling_categorical_f32(loom::type::index columns,
                             loom::type::buffer<unsigned char> logits,
                             loom::type::offset logits_origin,
                             float temperature, float top_p, int top_k,
                             long long seed, long long position);
LOOM_DEVICE LOOM_TEMPLATE_DECL("sampling.categorical_excluding_f32")
int sampling_categorical_excluding_f32(
    loom::type::index columns, loom::type::buffer<unsigned char> logits,
    loom::type::offset logits_origin, int excluded_id, float temperature,
    float top_p, int top_k, long long seed, long long position);
LOOM_DEVICE LOOM_TEMPLATE_DECL("sampling.categorical_excluding")
int sampling_categorical_excluding(
    bool bf16_storage, loom::type::index columns,
    loom::type::buffer<unsigned char> logits, loom::type::offset logits_origin,
    int excluded_id, float temperature, float top_p, int top_k, long long seed,
    long long position);
LOOM_DEVICE LOOM_TEMPLATE_DECL("sampling.categorical_full_nucleus")
int sampling_categorical_full_nucleus(
    bool bf16_storage, loom::type::index columns,
    loom::type::buffer<unsigned char> logits, loom::type::offset logits_origin,
    int excluded_id, float temperature, float top_p, int top_k, long long seed,
    long long position);
LOOM_DEVICE LOOM_TEMPLATE_DECL("sampling.full_nucleus.workspace")
loom::type::buffer<unsigned char> sampling_full_nucleus_workspace();
LOOM_DEVICE LOOM_TEMPLATE_DECL("sampling.full_nucleus.draw")
int sampling_full_nucleus_draw(
    loom::type::buffer<unsigned char> key_storage, bool bf16_storage,
    loom::type::index columns, loom::type::buffer<unsigned char> logits,
    loom::type::offset logits_origin, int excluded_id, float temperature,
    float top_p, int top_k, long long seed, long long position);
LOOM_DEVICE LOOM_TEMPLATE_DECL("sampling.categorical_policy")
int sampling_categorical_policy(
    loom::type::buffer<unsigned char> key_storage, bool full_nucleus,
    bool bf16_storage, loom::type::index columns,
    loom::type::buffer<unsigned char> logits, loom::type::offset logits_origin,
    int excluded_id, float temperature, float top_p, int top_k, long long seed,
    long long position);
LOOM_DEVICE LOOM_TEMPLATE_DECL("sampling.reduce_key")
long long sampling_reduce_key(long long key, bool minimum);
LOOM_DEVICE LOOM_TEMPLATE_DECL("sampling.shortlist")
int sampling_shortlist(loom::type::buffer<unsigned char> key_storage,
                       bool bf16_storage, loom::type::index columns,
                       loom::type::buffer<unsigned char> logits,
                       loom::type::offset origin, int excluded, long long peak,
                       float maximum_logit, float temperature, float top_p,
                       int top_k, long long seed, long long position);

#endif  // QWEN3_CODER_NEXT_LOOM_MOTIF_H_
