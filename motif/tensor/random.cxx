// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Counter-based Philox and Box-Muller sampling primitives.

#include "../motif.h"

using Index = loom::type::index;

// Stateless Philox4x32-10. Counter and key words are bit patterns; arithmetic
// wraps modulo 2^32.
LOOM_TEMPLATE_DEF(random_philox4x32)
PhiloxResult random_philox4x32_provider(int counter0, int counter1,
                                        int counter2, int counter3, int seed0,
                                        int seed1) {
  Index c0{0};
  Index c1{1};
  Index c10{10};
  unsigned long long left_multiplier = 3528531795ULL;
  unsigned long long right_multiplier = 3449720151ULL;
  unsigned long long shift = 32ULL;
  int key_step0_i = -1640531527;
  int key_step1_i = -1150833019;
  unsigned int key_step0 = static_cast<unsigned int>(key_step0_i);
  unsigned int key_step1 = static_cast<unsigned int>(key_step1_i);
  unsigned int a = static_cast<unsigned int>(counter0);
  unsigned int b = static_cast<unsigned int>(counter1);
  unsigned int c = static_cast<unsigned int>(counter2);
  unsigned int d = static_cast<unsigned int>(counter3);
  unsigned int key0 = static_cast<unsigned int>(seed0);
  unsigned int key1 = static_cast<unsigned int>(seed1);
  for (Index round = c0; round < c10; round = round + c1) {
    unsigned long long wide_a = static_cast<unsigned long long>(a);
    unsigned long long wide_c = static_cast<unsigned long long>(c);
    unsigned long long left = wide_a * left_multiplier;
    unsigned long long right = wide_c * right_multiplier;
    unsigned long long left_high = left >> shift;
    unsigned long long right_high = right >> shift;
    unsigned int left_high32 = static_cast<unsigned int>(left_high);
    unsigned int right_high32 = static_cast<unsigned int>(right_high);
    unsigned int left_low = static_cast<unsigned int>(left);
    unsigned int right_low = static_cast<unsigned int>(right);
    unsigned int mixed_a = right_high32 ^ b;
    unsigned int next_a = mixed_a ^ key0;
    unsigned int mixed_c = left_high32 ^ d;
    unsigned int next_c = mixed_c ^ key1;
    unsigned int next_key0 = key0 + key_step0;
    unsigned int next_key1 = key1 + key_step1;
    a = next_a;
    b = right_low;
    c = next_c;
    d = left_low;
    key0 = next_key0;
    key1 = next_key1;
  }
  return {static_cast<int>(a), static_cast<int>(b), static_cast<int>(c),
          static_cast<int>(d)};
}

// Box-Muller in F32. Radial uniforms are clamped to the nearest finite open
// endpoint after conversion; zero words retain the half-bin offset.
LOOM_TEMPLATE_DEF(random_normal_pair)
NormalPairResult random_normal_pair_provider(int radius_word,
                                             int angle_word) {
  float scale = 2.3283064365386963e-10f;
  float half = 0.5f;
  float upper = 0.99999994039535522f;
  float cn2_0 = -2.0f;
  float radial = static_cast<float>(static_cast<unsigned int>(radius_word));
  float angular = static_cast<float>(static_cast<unsigned int>(angle_word));
  float radial_offset = radial + half;
  float angular_offset = angular + half;
  float radial_unit = radial_offset * scale;
  float angle = angular_offset * scale;
  float uniform = loom::scalar::minnumf(radial_unit, upper);
  float logarithm = loom::scalar::approximate::logf(uniform);
  float squared = logarithm * cn2_0;
  float radius = loom::scalar::sqrtf(squared);
  float cosine = loom::scalar::approximate::costurnsf(angle);
  float sine = loom::scalar::approximate::sinturnsf(angle);
  float a = radius * cosine;
  float b = radius * sine;
  return {a, b};
}
