// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Finite-logit ordering keys, exact support cutoff, bounded top-k, and device
// categorical sampling providers.

#include "../motif.h"

#include <stdfloat>

using Index = loom::type::index;
using Offset = loom::type::offset;
using Bytes = loom::type::buffer<unsigned char>;

[[loom::fastmath("arcp")]]
static LOOM_INLINE float sampling_div_arcp(float lhs, float rhs) {
  return lhs / rhs;
}

static LOOM_INLINE float sampling_load_logit(bool bf16_storage, Index columns,
                                             Index column, Bytes logits,
                                             Offset origin) {
  float value = 0.0f;
  if (bf16_storage) {
    auto logits_bf16 = loom::buffer::cast<std::bfloat16_t>(logits);
    auto input = loom::buffer::view<loom::type::dynamic>(
        logits_bf16, origin, loom::type::indices{columns});
    std::bfloat16_t packed = loom::view::load(input, column);
    value = static_cast<float>(packed);
  } else {
    auto logits_f32 = loom::buffer::cast<float>(logits);
    auto input = loom::buffer::view<loom::type::dynamic>(
        logits_f32, origin, loom::type::indices{columns});
    value = loom::view::load(input, column);
  }
  return value;
}

// Unsigned greater keys select larger finite F32 logits, then smaller
// nonnegative I32 vocabulary IDs. Both signed zeros compare equally.
long long sampling_key(float value, int id) {
  unsigned int value_bits = __builtin_bit_cast(unsigned int, value);
  unsigned int zero32 = 0u;
  unsigned int magnitude_mask = 2147483647u;
  unsigned int magnitude = value_bits & magnitude_mask;
  bool is_zero = magnitude == zero32;
  unsigned int bits = is_zero ? zero32 : value_bits;
  unsigned int sign = 2147483648u;
  unsigned int all_bits = 4294967295u;
  bool negative = static_cast<int>(bits) < 0;
  unsigned int mask = negative ? all_bits : sign;
  unsigned int ordered = bits ^ mask;
  unsigned int inverse = static_cast<unsigned int>(id) ^ all_bits;
  unsigned long long high = static_cast<unsigned long long>(ordered);
  unsigned long long low = static_cast<unsigned long long>(inverse);
  unsigned long long shift = 32ULL;
  unsigned long long shifted = high << shift;
  unsigned long long key = shifted | low;
  return static_cast<long long>(key);
}

// Independent per-token exponential races implement a categorical draw.
static LOOM_INLINE float sampling_race(float logit, float maximum,
                                       float temperature, long long seed,
                                       long long position, int id) {
  unsigned long long shift64 = 32ULL;
  unsigned long long seed_u = static_cast<unsigned long long>(seed);
  unsigned long long position_u = static_cast<unsigned long long>(position);
  unsigned long long seed_high = seed_u >> shift64;
  unsigned long long position_high = position_u >> shift64;
  int key0 = static_cast<int>(seed_u);
  int key1 = static_cast<int>(seed_high);
  int counter1 = static_cast<int>(position_u);
  int counter2 = static_cast<int>(position_high);
  int domain = 0;
  PhiloxResult philox =
      random_philox4x32(id, counter1, counter2, domain, key0, key1);
  int word = philox.word0;
  unsigned int shift = 8u;
  unsigned int mantissa =
      static_cast<unsigned int>(word) >> shift;
  float number = static_cast<float>(mantissa);
  float half = 0.5f;
  float scale = 5.9604644775390625e-08f;
  float upper = 0.99999994039535522f;
  float offset = number + half;
  float unit = offset * scale;
  float uniform = loom::scalar::minnumf(unit, upper);
  float log_uniform = loom::scalar::approximate::logf(uniform);
  float exponential = -log_uniform;
  float noise = loom::scalar::approximate::logf(exponential);
  float centered = logit - maximum;
  float scaled = sampling_div_arcp(centered, temperature);
  return scaled - noise;
}

// Lexicographic pair reduction using the native 32-bit collective payload.
LOOM_DEVICE
LOOM_TEMPLATE_DEF(sampling_reduce_key)
long long sampling_reduce_key_provider(long long key, bool minimum) {
  unsigned long long shift = 32ULL;
  unsigned long long key_u = static_cast<unsigned long long>(key);
  unsigned long long high64 = key_u >> shift;
  unsigned int high = static_cast<unsigned int>(high64);
  unsigned int low = static_cast<unsigned int>(key_u);
  unsigned int c0 = 0u;
  unsigned int all_bits = 4294967295u;
  unsigned int result_high = 0u;
  unsigned int result_low = 0u;
  if (minimum) {
    unsigned int best_high =
        loom::kernel::workgroup::reduce::minui(high);
    bool matches = high == best_high;
    unsigned int candidate = matches ? low : all_bits;
    unsigned int best_low =
        loom::kernel::workgroup::reduce::minui(candidate);
    result_high = best_high;
    result_low = best_low;
  } else {
    unsigned int best_high =
        loom::kernel::workgroup::reduce::maxui(high);
    bool matches = high == best_high;
    unsigned int candidate = matches ? low : c0;
    unsigned int best_low =
        loom::kernel::workgroup::reduce::maxui(candidate);
    result_high = best_high;
    result_low = best_low;
  }
  unsigned long long upper = static_cast<unsigned long long>(result_high);
  unsigned long long lower = static_cast<unsigned long long>(result_low);
  unsigned long long shifted = upper << shift;
  unsigned long long result = shifted | lower;
  return static_cast<long long>(result);
}

// Exact support selection over a total order, without a candidate-count cap.
LOOM_DEVICE
LOOM_TEMPLATE_DEF(sampling_cutoff)
long long sampling_cutoff_provider(
    bool bf16_storage, Index columns_value, Bytes logits, Offset logits_origin,
    int excluded_id, long long minimum, long long maximum, float target,
    bool weighted, bool drop_crossing, float maximum_logit,
    float temperature) {
  loom::assume(loom::predicate::range(columns_value, 1, 16777216));
  Index columns = columns_value;
  Offset origin{0};
  Index begin{0};
  Index c1_index{1};
  Index last = columns - c1_index;
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  Index threads{256};
  unsigned long long zero64 = 0ULL;
  unsigned long long ones64 = 18446744073709551615ULL;
  unsigned long long one64 = 1ULL;
  float c0 = 0.0f;
  float c1 = 1.0f;
  bool true_value = true;
  bool false_value = false;
  unsigned long long minimum_u = static_cast<unsigned long long>(minimum);
  unsigned long long maximum_u = static_cast<unsigned long long>(maximum);
  unsigned long long low = minimum_u;
  unsigned long long high = maximum_u;
  float remaining = target;
  while (low < high) {
    unsigned long long distance = high - low;
    unsigned long long half = distance >> one64;
    unsigned long long pivot = low + half;
    float upper_mass = c0;
    unsigned long long upper_min = ones64;
    unsigned long long upper_max = zero64;
    unsigned long long lower_min = ones64;
    unsigned long long lower_max = zero64;
    for (Index base = begin; base < columns; base = base + threads) {
      Index candidate = base + thread;
      bool live = loom::index::ult(candidate, columns);
      Index clamped = loom::index::min(candidate, last);
      loom::assume(loom::predicate::ge(clamped, 0) &&
                   loom::predicate::lt(clamped, columns));
      Index column = clamped;
      float value = sampling_load_logit(bf16_storage, columns, column, logits,
                                        logits_origin);
      int id = loom::index::cast<int>(column);
      long long key_signed = sampling_key(value, id);
      unsigned long long key = static_cast<unsigned long long>(key_signed);
      bool after = key >= low;
      bool before = key <= high;
      bool bounded = after && before;
      bool permitted = id != excluded_id;
      bool present = live && permitted;
      bool inside = bounded && present;
      bool above = key > pivot;
      bool below = key <= pivot;
      bool upper = inside && above;
      bool lower = inside && below;
      float contribution = c0;
      if (upper) {
        float weight = c1;
        if (weighted) {
          float difference = value - maximum_logit;
          float scaled = sampling_div_arcp(difference, temperature);
          weight = loom::scalar::approximate::expf(scaled);
        }
        contribution = weight;
      } else {
        contribution = c0;
      }
      unsigned long long u_low = upper ? key : ones64;
      unsigned long long u_high = upper ? key : zero64;
      unsigned long long l_low = lower ? key : ones64;
      unsigned long long l_high = lower ? key : zero64;
      float next_mass = upper_mass + contribution;
      unsigned long long next_umin =
          u_low < upper_min ? u_low : upper_min;
      unsigned long long next_umax =
          u_high > upper_max ? u_high : upper_max;
      unsigned long long next_lmin =
          l_low < lower_min ? l_low : lower_min;
      unsigned long long next_lmax =
          l_high > lower_max ? l_high : lower_max;
      upper_mass = next_mass;
      upper_min = next_umin;
      upper_max = next_umax;
      lower_min = next_lmin;
      lower_max = next_lmax;
    }
    float mass = loom::kernel::workgroup::reduce::addf(upper_mass);
    long long umin_signed =
        sampling_reduce_key(static_cast<long long>(upper_min), true_value);
    long long umax_signed =
        sampling_reduce_key(static_cast<long long>(upper_max), false_value);
    long long lmin_signed =
        sampling_reduce_key(static_cast<long long>(lower_min), true_value);
    long long lmax_signed =
        sampling_reduce_key(static_cast<long long>(lower_max), false_value);
    unsigned long long umin = static_cast<unsigned long long>(umin_signed);
    unsigned long long umax = static_cast<unsigned long long>(umax_signed);
    unsigned long long lmin = static_cast<unsigned long long>(lmin_signed);
    unsigned long long lmax = static_cast<unsigned long long>(lmax_signed);
    bool reached = mass >= remaining;
    bool exceeded = mass > remaining;
    bool take_upper = drop_crossing ? exceeded : reached;
    unsigned long long next_low = take_upper ? umin : lmin;
    unsigned long long next_high = take_upper ? umax : lmax;
    float rest = remaining - mass;
    float next_target = take_upper ? remaining : rest;
    low = next_low;
    high = next_high;
    remaining = next_target;
  }
  unsigned long long after = low + one64;
  unsigned long long exclusive = after < maximum_u ? after : maximum_u;
  unsigned long long bound = drop_crossing ? exclusive : low;
  return static_cast<long long>(bound);
}

// Try a bounded top-k over a full-vocabulary nucleus.
LOOM_DEVICE
LOOM_TEMPLATE_DEF(sampling_shortlist)
int sampling_shortlist_provider(
    Bytes key_storage, bool bf16_storage, Index row_width, Bytes logits,
    Offset origin, int excluded, long long peak, float maximum_logit,
    float temperature, float top_p, int top_k, long long seed,
    long long position) {
  loom::assume(loom::predicate::range(row_width, 1, 8192));
  Index columns = row_width;
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index width{256};
  Index stripe_count{32};
  Offset storage_origin{0};
  auto key_storage_i64 = loom::buffer::cast<long long>(key_storage);
  auto keys = loom::buffer::view<256>(key_storage_i64, storage_origin, {});
  unsigned long long empty = 0ULL;
  unsigned long long full = 18446744073709551615ULL;
  int all_bits = -1;
  unsigned int zero32 = 0u;
  unsigned int one32 = 1u;
  float empty_mass = 0.0f;
  float no_score = -__builtin_inff();
  int no_id = 2147483647;
  bool true_value = true;
  loom::view::store(peak, keys, lane);
  loom::kernel::barrier<loom::memory_space::workgroup,
                        loom::atomic::scope::workgroup,
                        loom::atomic::ordering::acq_rel>();
  bool owns_stripe = loom::index::ult(lane, stripe_count);
  unsigned long long stripe_maximum = full;
  if (owns_stripe) {
    unsigned long long top = empty;
    for (Index worker = lane; worker < width; worker = worker + stripe_count) {
      long long value_signed = loom::view::load(keys, worker);
      unsigned long long value = static_cast<unsigned long long>(value_signed);
      unsigned long long next = value > top ? value : top;
      top = next;
    }
    stripe_maximum = top;
  }
  long long threshold_signed = sampling_reduce_key(
      static_cast<long long>(stripe_maximum), true_value);
  unsigned long long threshold =
      static_cast<unsigned long long>(threshold_signed);
  unsigned int mask = zero32;
  float local_mass = empty_mass;
  for (Index column = lane; column < columns; column = column + width) {
    float score = sampling_load_logit(bf16_storage, columns, column, logits,
                                      origin);
    int id = loom::index::cast<int>(column);
    long long key_signed = sampling_key(score, id);
    unsigned long long key = static_cast<unsigned long long>(key_signed);
    bool above = key >= threshold;
    bool allowed = id != excluded;
    bool live = above && allowed;
    unsigned int stripe_shift = 8u;
    unsigned int stripe =
        static_cast<unsigned int>(id) >> stripe_shift;
    unsigned int flag = live ? one32 : zero32;
    unsigned int bit = flag << stripe;
    unsigned int next_mask = mask | bit;
    float centered = score - maximum_logit;
    float scaled = sampling_div_arcp(centered, temperature);
    float weight = loom::scalar::approximate::expf(scaled);
    float term = allowed ? weight : empty_mass;
    float next_mass = local_mass + term;
    mask = next_mask;
    local_mass = next_mass;
  }
  unsigned int count = loom::scalar::ctpopi(mask);
  unsigned int survivors = loom::kernel::workgroup::reduce::addi(count);
  unsigned int limit = 256u;
  bool fits = survivors <= limit;
  int winner = all_bits;
  if (fits) {
    float mass = loom::kernel::workgroup::reduce::addf(local_mass);
    float budget = mass * top_p;
    bool no_cutoff = budget >= mass;
    unsigned int start = loom::kernel::workgroup::scan::addi<
        loom::kernel::scan_mode::exclusive>(count);
    loom::kernel::barrier<loom::memory_space::workgroup,
                          loom::atomic::scope::workgroup,
                          loom::atomic::ordering::acq_rel>();
    unsigned int bits = mask;
    unsigned int offset = start;
    while (bits != zero32) {
      unsigned int bit = loom::scalar::cttzi(bits);
      Index stripe = loom::index::cast(bit);
      Index candidate = loom::index::madd(stripe, width, lane);
      loom::assume(loom::predicate::ge(candidate, 0) &&
                   loom::predicate::lt(candidate, columns));
      Index column = candidate;
      float score = sampling_load_logit(bf16_storage, columns, column, logits,
                                        origin);
      int id = loom::index::cast<int>(column);
      long long key_signed = sampling_key(score, id);
      Index at = loom::index::cast(offset);
      loom::assume(loom::predicate::range(at, 0, 255));
      Index slot = at;
      loom::view::store(key_signed, keys, slot);
      unsigned int prior = bits - one32;
      unsigned int rest = bits & prior;
      unsigned int next = offset + one32;
      bits = rest;
      offset = next;
    }
    loom::kernel::barrier<loom::memory_space::workgroup,
                          loom::atomic::scope::workgroup,
                          loom::atomic::ordering::acq_rel>();
    Index length = loom::index::cast(survivors);
    bool valid = loom::index::ult(lane, length);
    long long key_signed = 0LL;
    int id = 0;
    float race = no_score;
    float weight = empty_mass;
    if (valid) {
      long long loaded = loom::view::load(keys, lane);
      key_signed = loaded;
      unsigned long long key_u = static_cast<unsigned long long>(loaded);
      int inverse_id = static_cast<int>(key_u);
      int next_id = inverse_id ^ all_bits;
      Index index = loom::index::cast(next_id);
      loom::assume(loom::predicate::ge(index, 0) &&
                   loom::predicate::lt(index, columns));
      Index column = index;
      float score = sampling_load_logit(bf16_storage, columns, column, logits,
                                        origin);
      float draw = sampling_race(score, maximum_logit, temperature, seed,
                                 position, next_id);
      float centered = score - maximum_logit;
      float scaled = sampling_div_arcp(centered, temperature);
      float next_weight = loom::scalar::approximate::expf(scaled);
      id = next_id;
      race = draw;
      weight = next_weight;
    } else {
      key_signed = static_cast<long long>(empty);
      id = static_cast<int>(zero32);
      race = no_score;
      weight = empty_mass;
    }
    unsigned int slot_bits = 8u;
    unsigned int slot_mask = 255u;
    int lane32 = loom::index::cast<int>(lane);
    unsigned int shifted_id =
        static_cast<unsigned int>(id) << slot_bits;
    unsigned int entry =
        shifted_id | static_cast<unsigned int>(lane32);
    float roundoff = 0.0001220703125f;
    float margin = mass * roundoff;
    unsigned int max_probes = 8u;
    unsigned long long floor = empty;
    unsigned int probes = max_probes;
    int chosen = all_bits;
    while (probes != zero32) {
      bool remaining = static_cast<unsigned long long>(key_signed) > floor;
      float active_race = remaining ? race : no_score;
      float best = loom::kernel::workgroup::reduce::maxnumf(active_race);
      bool tie = active_race == best;
      bool contender = remaining && tie;
      int candidate = contender ? static_cast<int>(entry) : no_id;
      int first = loom::kernel::workgroup::reduce::minsi(candidate);
      int winner_id = static_cast<int>(
          static_cast<unsigned int>(first) >> slot_bits);
      unsigned int slot32 =
          static_cast<unsigned int>(first) & slot_mask;
      Index slot = loom::index::cast(slot32);
      long long boundary_signed = loom::view::load(keys, slot);
      unsigned long long boundary =
          static_cast<unsigned long long>(boundary_signed);
      unsigned long long key_u =
          static_cast<unsigned long long>(key_signed);
      bool higher = key_u > boundary;
      bool at_or_above = key_u >= boundary;
      unsigned int vote = higher ? one32 : zero32;
      float term = at_or_above ? weight : empty_mass;
      unsigned int rank = loom::kernel::workgroup::reduce::addi(vote);
      float prefix = loom::kernel::workgroup::reduce::addf(term);
      bool within_k =
          rank < static_cast<unsigned int>(top_k);
      bool is_top = rank == zero32;
      bool fixed = is_top || no_cutoff;
      bool within_p = prefix <= budget;
      bool mass_ok = fixed || within_p;
      bool eligible = within_k && mass_ok;
      float delta = prefix - budget;
      float distance = loom::scalar::absf(delta);
      bool close = distance <= margin;
      bool depends_on_mass = !fixed;
      bool affected = within_k && depends_on_mass;
      bool ambiguous = affected && close;
      bool missing_race = first == no_id;
      bool fallback = ambiguous || missing_race;
      bool done = eligible || fallback;
      unsigned int left = probes - one32;
      unsigned int next_probes = done ? zero32 : left;
      int accepted = eligible ? winner_id : all_bits;
      int next_result = fallback ? all_bits : accepted;
      floor = boundary;
      probes = next_probes;
      chosen = next_result;
    }
    winner = chosen;
  }
  return winner;
}

// Temperature -> top-k -> nucleus -> categorical selection.
LOOM_DEVICE
LOOM_TEMPLATE_DEF(sampling_categorical_f32)
int sampling_categorical_f32_provider(
    Index columns, Bytes logits, Offset logits_origin, float temperature,
    float top_p, int top_k, long long seed, long long position) {
  int none = -1;
  return sampling_categorical_excluding_f32(
      columns, logits, logits_origin, none, temperature, top_p, top_k, seed,
      position);
}

// A turn may exclude one vocabulary ID before any support or winner selection.
LOOM_DEVICE
LOOM_TEMPLATE_DEF(sampling_categorical_excluding_f32)
int sampling_categorical_excluding_f32_provider(
    Index columns, Bytes logits, Offset logits_origin, int excluded_id,
    float temperature, float top_p, int top_k, long long seed,
    long long position) {
  bool bf16_storage = false;
  return sampling_categorical_excluding(
      bf16_storage, columns, logits, logits_origin, excluded_id, temperature,
      top_p, top_k, seed, position);
}

LOOM_DEVICE
LOOM_TEMPLATE_DEF(sampling_categorical_excluding)
int sampling_categorical_excluding_provider(
    bool bf16_storage, Index columns_value, Bytes logits, Offset logits_origin,
    int excluded_id, float temperature, float top_p, int top_k, long long seed,
    long long position) {
  Bytes unused = loom::buffer::null<unsigned char>();
  bool full = false;
  return sampling_categorical_policy(
      unused, full, bf16_storage, columns_value, logits, logits_origin,
      excluded_id, temperature, top_p, top_k, seed, position);
}

LOOM_DEVICE
LOOM_TEMPLATE_DEF(sampling_full_nucleus_workspace)
Bytes sampling_full_nucleus_workspace_provider() {
  Offset key_bytes{2048};
  auto* key_storage =
      loom::buffer::alloca<loom::memory_space::workgroup, 8>(key_bytes);
  return loom::buffer::root(key_storage);
}

LOOM_DEVICE
LOOM_TEMPLATE_DEF(sampling_categorical_full_nucleus)
int sampling_categorical_full_nucleus_provider(
    bool bf16_storage, Index columns_value, Bytes logits, Offset logits_origin,
    int excluded_id, float temperature, float top_p, int top_k, long long seed,
    long long position) {
  Bytes key_storage = sampling_full_nucleus_workspace();
  return sampling_full_nucleus_draw(
      key_storage, bf16_storage, columns_value, logits, logits_origin,
      excluded_id, temperature, top_p, top_k, seed, position);
}

LOOM_DEVICE
LOOM_TEMPLATE_DEF(sampling_full_nucleus_draw)
int sampling_full_nucleus_draw_provider(
    Bytes key_storage, bool bf16_storage, Index columns_value, Bytes logits,
    Offset logits_origin, int excluded_id, float temperature, float top_p,
    int top_k, long long seed, long long position) {
  bool full = true;
  return sampling_categorical_policy(
      key_storage, full, bf16_storage, columns_value, logits, logits_origin,
      excluded_id, temperature, top_p, top_k, seed, position);
}

LOOM_DEVICE
LOOM_TEMPLATE_DEF(sampling_categorical_policy)
int sampling_categorical_policy_provider(
    Bytes key_storage, bool full_nucleus, bool bf16_storage,
    Index columns_value, Bytes logits, Offset logits_origin, int excluded_id,
    float temperature, float top_p, int top_k, long long seed,
    long long position) {
  loom::assume(loom::predicate::range(columns_value, 1, 16777216));
  Index columns = columns_value;
  Offset origin{0};
  Index begin{0};
  Index c1_index{1};
  Index last = columns - c1_index;
  Index thread = static_cast<Index>(loom::kernel::workitem::id.x);
  Index threads{256};
  unsigned long long zero64 = 0ULL;
  unsigned long long ones64 = 18446744073709551615ULL;
  unsigned int zero32 = 0u;
  unsigned int one32 = 1u;
  int largest = 2147483647;
  float c0 = 0.0f;
  float c1 = 1.0f;
  float negative = -__builtin_inff();
  Index iterations =
      (columns + Index{255}) / Index{256};
  unsigned long long local_min = ones64;
  unsigned long long local_max = zero64;
  float local_logit = negative;
  [[loom::unroll(8), loom::schedule("recurrence")]]
  for (Index iteration = Index{0}; iteration < iterations;
       iteration = iteration + Index{1}) {
    Index base = iteration * Index{256};
    Index candidate = base + thread;
    bool live = loom::index::ult(candidate, columns);
    Index clamped = loom::index::min(candidate, last);
    loom::assume(loom::predicate::ge(clamped, 0) &&
                 loom::predicate::lt(clamped, columns));
    Index column = clamped;
    float value = sampling_load_logit(bf16_storage, columns, column, logits,
                                      logits_origin);
    int id = loom::index::cast<int>(column);
    long long key_signed = sampling_key(value, id);
    unsigned long long key = static_cast<unsigned long long>(key_signed);
    bool permitted = id != excluded_id;
    bool present = live && permitted;
    unsigned long long low = present ? key : ones64;
    unsigned long long high = present ? key : zero64;
    unsigned long long next_min =
        low < local_min ? low : local_min;
    unsigned long long next_max =
        high > local_max ? high : local_max;
    float eligible_value = present ? value : negative;
    float next_logit =
        loom::scalar::maxnumf(local_logit, eligible_value);
    local_min = next_min;
    local_max = next_max;
    local_logit = next_logit;
  }
  bool true_value = true;
  bool false_value = false;
  float maximum_logit =
      loom::kernel::workgroup::reduce::maxnumf(local_logit);
  bool greedy = temperature == c0;
  bool single = static_cast<unsigned int>(top_k) == one32;
  bool deterministic = greedy || single;
  int max_k = 32;
  Index max_columns{8192};
  bool requested = static_cast<unsigned int>(top_k) > one32;
  bool bounded_k = static_cast<unsigned int>(top_k) <=
                   static_cast<unsigned int>(max_k);
  bool rank_fits = requested && bounded_k;
  bool row_fits = loom::index::ule(columns, max_columns);
  bool bounded_row = rank_fits && row_fits;
  bool full_row = full_nucleus && bounded_row;
  bool stochastic = temperature > c0;
  bool use_shortlist = full_row && stochastic;
  int missing = -1;
  int shortlisted = missing;
  if (use_shortlist) {
    shortlisted = sampling_shortlist(
        key_storage, bf16_storage, columns, logits, origin, excluded_id,
        static_cast<long long>(local_max), maximum_logit, temperature, top_p,
        top_k, seed, position);
  }
  bool found = shortlisted != missing;
  long long maximum_signed =
      sampling_reduce_key(static_cast<long long>(local_max), false_value);
  bool resolved = deterministic || found;
  int all_bits = -1;
  int selected = all_bits;
  if (resolved) {
    unsigned long long maximum_u =
        static_cast<unsigned long long>(maximum_signed);
    int inverse = static_cast<int>(maximum_u);
    int id = inverse ^ all_bits;
    int winner = deterministic ? id : shortlisted;
    selected = winner;
  } else {
    long long minimum_signed =
        sampling_reduce_key(static_cast<long long>(local_min), true_value);
    unsigned long long minimum_u =
        static_cast<unsigned long long>(minimum_signed);
    long long hard_maximum_signed = static_cast<long long>(local_max);
    unsigned long long hard_maximum_u =
        static_cast<unsigned long long>(hard_maximum_signed);
    bool cap_requested = static_cast<unsigned int>(top_k) != zero32;
    int vocabulary = loom::index::cast<int>(columns);
    unsigned int vocabulary_u = static_cast<unsigned int>(vocabulary);
    bool has_exclusion =
        static_cast<unsigned int>(excluded_id) <
        static_cast<unsigned int>(vocabulary);
    unsigned int excluded_count = has_exclusion ? one32 : zero32;
    unsigned int eligible_count = vocabulary_u - excluded_count;
    unsigned int top_k_u = static_cast<unsigned int>(top_k);
    unsigned int effective_k =
        top_k_u < eligible_count ? top_k_u : eligible_count;
    bool cap_filters = effective_k < eligible_count;
    bool bounded = cap_requested && cap_filters;
    float rank = static_cast<float>(effective_k);
    long long topk_cutoff = minimum_signed;
    if (bounded) {
      topk_cutoff = sampling_cutoff(
          bf16_storage, columns, logits, logits_origin, excluded_id,
          minimum_signed, hard_maximum_signed, rank, false, false,
          maximum_logit, temperature);
    }
    bool nucleus = top_p < c1;
    long long cutoff = topk_cutoff;
    if (nucleus) {
      long long mass_lower =
          full_nucleus ? minimum_signed : topk_cutoff;
      unsigned long long mass_lower_u =
          static_cast<unsigned long long>(mass_lower);
      float loop_mass = c0;
      for (Index base = begin; base < columns; base = base + threads) {
        Index candidate = base + thread;
        bool live = loom::index::ult(candidate, columns);
        Index clamped = loom::index::min(candidate, last);
        loom::assume(loom::predicate::ge(clamped, 0) &&
                     loom::predicate::lt(clamped, columns));
        Index column = clamped;
        float value = sampling_load_logit(bf16_storage, columns, column, logits,
                                          logits_origin);
        int id = loom::index::cast<int>(column);
        long long key_signed = sampling_key(value, id);
        unsigned long long key = static_cast<unsigned long long>(key_signed);
        bool included = key >= mass_lower_u;
        bool permitted = id != excluded_id;
        bool present = live && permitted;
        bool eligible = included && present;
        float difference = value - maximum_logit;
        float scaled = sampling_div_arcp(difference, temperature);
        float weight = loom::scalar::approximate::expf(scaled);
        float contribution = eligible ? weight : c0;
        float next = loop_mass + contribution;
        loop_mass = next;
      }
      float mass = loom::kernel::workgroup::reduce::addf(loop_mass);
      float target = mass * top_p;
      long long mass_cutoff = sampling_cutoff(
          bf16_storage, columns, logits, logits_origin, excluded_id,
          minimum_signed, hard_maximum_signed, target, true, full_nucleus,
          maximum_logit, temperature);
      bool rounded_full = target >= mass;
      unsigned long long topk_u =
          static_cast<unsigned long long>(topk_cutoff);
      unsigned long long mass_cutoff_u =
          static_cast<unsigned long long>(mass_cutoff);
      unsigned long long intersect_u =
          topk_u > mass_cutoff_u ? topk_u : mass_cutoff_u;
      long long intersect = static_cast<long long>(intersect_u);
      long long full_cutoff = rounded_full ? topk_cutoff : intersect;
      cutoff = full_nucleus ? full_cutoff : mass_cutoff;
    }
    unsigned long long cutoff_u =
        static_cast<unsigned long long>(cutoff);
    float local_race = negative;
    int local_id = largest;
    for (Index base = begin; base < columns; base = base + threads) {
      Index candidate = base + thread;
      bool live = loom::index::ult(candidate, columns);
      Index clamped = loom::index::min(candidate, last);
      loom::assume(loom::predicate::ge(clamped, 0) &&
                   loom::predicate::lt(clamped, columns));
      Index column = clamped;
      float value = sampling_load_logit(bf16_storage, columns, column, logits,
                                        logits_origin);
      int id = loom::index::cast<int>(column);
      long long key_signed = sampling_key(value, id);
      unsigned long long key = static_cast<unsigned long long>(key_signed);
      bool included = key >= cutoff_u;
      bool permitted = id != excluded_id;
      bool present = live && permitted;
      bool eligible = included && present;
      float race = negative;
      if (eligible) {
        race = sampling_race(value, maximum_logit, temperature, seed,
                             position, id);
      } else {
        race = negative;
      }
      bool greater = race > local_race;
      bool tie = race == local_race;
      bool earlier = id < local_id;
      bool earlier_tie = tie && earlier;
      bool better = greater || earlier_tie;
      bool take = eligible && better;
      float next = take ? race : local_race;
      int next_id = take ? id : local_id;
      local_race = next;
      local_id = next_id;
    }
    float winning =
        loom::kernel::workgroup::reduce::maxnumf(local_race);
    bool owns = local_race == winning;
    int candidate = owns ? local_id : largest;
    int id = loom::kernel::workgroup::reduce::minsi(candidate);
    selected = id;
  }
  return selected;
}
