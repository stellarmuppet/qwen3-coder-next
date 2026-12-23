// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Gated delta-network state update providers shared by Qwen GDN kernels.

#include "../motif.h"

using Float32 = GatedDeltaFloat32;

[[loom::fastmath("nnan", "ninf", "nsz")]]
static LOOM_INLINE Float32 gated_delta_decay_fragment(Float32 prior,
                                                      float decay) {
  Float32 decays = decay;
  return prior * decays;
}

[[loom::fastmath("reassoc", "nnan", "ninf", "nsz", "contract")]]
static LOOM_INLINE Float32 gated_delta_correct_fragment(Float32 decayed,
                                                        Float32 key,
                                                        float delta) {
  Float32 deltas = delta;
  Float32 correction = key * deltas;
  return decayed + correction;
}

[[loom::fastmath("reassoc", "nnan", "ninf", "nsz", "contract")]]
static LOOM_INLINE Float32 gated_delta_scale_fragment(Float32 value,
                                                      Float32 other) {
  return value * other;
}

[[loom::fastmath("reassoc", "nnan", "ninf", "nsz", "contract")]]
static LOOM_INLINE float gated_delta_reduce_fragment(Float32 value) {
  float sum_identity = 0.0f;
  return loom::vector::reduce::addf(value, sum_identity);
}

LOOM_DEVICE
LOOM_TEMPLATE_DEF(gated_delta_factor_128)
GatedDeltaFactorResult gated_delta_factor_128_provider(
    Float32 prior, Float32 query, Float32 key, float value, float decay,
    float update_gate) {
  Float32 decayed = gated_delta_decay_fragment(prior, decay);
  Float32 prediction_products = gated_delta_scale_fragment(decayed, key);
  float prediction_partial = gated_delta_reduce_fragment(prediction_products);
  float prediction = loom::kernel::subgroup::reduce::addf<4>(prediction_partial);
  float residual = value - prediction;
  float delta = residual * update_gate;
  Float32 updated = gated_delta_correct_fragment(decayed, key, delta);
  Float32 output_products = gated_delta_scale_fragment(updated, query);
  float output_partial = gated_delta_reduce_fragment(output_products);
  float output = loom::kernel::subgroup::reduce::addf<4>(output_partial);
  return {updated, output, delta};
}

LOOM_DEVICE
LOOM_TEMPLATE_DEF(gated_delta_update_128)
GatedDeltaUpdateResult gated_delta_update_128_provider(
    Float32 prior, Float32 query, Float32 key, float value, float decay,
    float update_gate) {
  GatedDeltaFactorResult result =
      gated_delta_factor_128(prior, query, key, value, decay, update_gate);
  return {result.updated, result.output};
}

LOOM_DEVICE
LOOM_TEMPLATE_DEF(gated_delta_replay_128)
Float32 gated_delta_replay_128_provider(Float32 prior, Float32 key,
                                        float decay, float delta) {
  Float32 decayed = gated_delta_decay_fragment(prior, decay);
  return gated_delta_correct_fragment(decayed, key, delta);
}
