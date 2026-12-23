// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Sampling defaults/options and request policy binding, matching the
// Qwen text-v2 state layout.

#include "../service.h"

struct JsonMembers {
  Bytes fields;
  int type;
  long long count;
};

[[loom::import("input")]] void require(int condition, ConstBytes diagnostic);
[[loom::import("json")]] JsonMembers members(ConstBytes value);
[[loom::import("json")]] long long unescape(ConstBytes source, long long offset,
                                              long long length, Bytes target,
                                              long long target_offset);
[[loom::import("json")]] long long parse_i64(ConstBytes source, long long offset,
                                             long long length);
[[loom::import("json")]] double parse_f64(ConstBytes source, long long offset,
                                          long long length);

static bool policy_equal(ConstBytes a, ConstBytes b) {
  Offset a_length = loom::buffer::length(a);
  Offset b_length = loom::buffer::length(b);
  bool same_length = a_length == b_length;
  bool same = false;
  if (same_length) {
    Offset c0{0};
    int compared = loom::buffer::compare::bytes(a, c0, b, c0, a_length);
    same = compared == 0;
  }
  return same;
}

static ConstBytes policy_range(ConstBytes text, long long begin, long long length) {
  loom::assume(loom::predicate::range(begin, 0, 9223372036854775807LL));
  loom::assume(loom::predicate::range(length, 0, 9223372036854775807LL));
  Offset start = loom::offset::cast(begin);
  Offset size = loom::offset::cast(length);
  Offset c0{0};
  auto* result_ptr =
      loom::buffer::alloca<loom::memory_space::private_, 1>(size);
  Bytes result = loom::buffer::root(result_ptr);
  loom::buffer::copy(text, start, result, c0, size);
  return loom::buffer::cast<const unsigned char>(result);
}

extern const unsigned char policy_sampling_key_name[] = {0x73, 0x61, 0x6d, 0x70, 0x6c, 0x69, 0x6e, 0x67};
extern const unsigned char policy_temperature_key[] = {0x74, 0x65, 0x6d, 0x70, 0x65, 0x72, 0x61, 0x74, 0x75, 0x72, 0x65};
extern const unsigned char policy_top_p_key[] = {0x74, 0x6f, 0x70, 0x5f, 0x70};
extern const unsigned char policy_top_k_key[] = {0x74, 0x6f, 0x70, 0x5f, 0x6b};
extern const unsigned char policy_seed_key[] = {0x73, 0x65, 0x65, 0x64};
extern const unsigned char policy_tool_choice_key[] = {0x74, 0x6f, 0x6f, 0x6c, 0x5f, 0x63, 0x68, 0x6f, 0x69, 0x63, 0x65};
extern const unsigned char policy_tool_choice_none[] = {0x6e, 0x6f, 0x6e, 0x65};
extern const unsigned char policy_sampling_error[] = {0x73, 0x61, 0x6d, 0x70, 0x6c, 0x69, 0x6e, 0x67, 0x20, 0x72, 0x65, 0x71, 0x75, 0x69, 0x72, 0x65, 0x73, 0x20, 0x74, 0x65, 0x6d, 0x70, 0x65, 0x72, 0x61, 0x74, 0x75, 0x72, 0x65, 0x3d, 0x30, 0x20, 0x6f, 0x72, 0x20, 0x70, 0x6f, 0x73, 0x69, 0x74, 0x69, 0x76, 0x65, 0x20, 0x6e, 0x6f, 0x72, 0x6d, 0x61, 0x6c, 0x20, 0x46, 0x33, 0x32, 0x2c, 0x20, 0x6e, 0x6f, 0x72, 0x6d, 0x61, 0x6c, 0x20, 0x46, 0x33, 0x32, 0x20, 0x74, 0x6f, 0x70, 0x5f, 0x70, 0x20, 0x69, 0x6e, 0x20, 0x28, 0x30, 0x2c, 0x31, 0x5d, 0x2c, 0x20, 0x6e, 0x6f, 0x6e, 0x6e, 0x65, 0x67, 0x61, 0x74, 0x69, 0x76, 0x65, 0x20, 0x49, 0x33, 0x32, 0x20, 0x74, 0x6f, 0x70, 0x5f, 0x6b, 0x2c, 0x20, 0x61, 0x6e, 0x64, 0x20, 0x73, 0x69, 0x67, 0x6e, 0x65, 0x64, 0x20, 0x49, 0x36, 0x34, 0x20, 0x73, 0x65, 0x65, 0x64, 0x3b, 0x20, 0x64, 0x75, 0x70, 0x6c, 0x69, 0x63, 0x61, 0x74, 0x65, 0x20, 0x61, 0x6e, 0x64, 0x20, 0x75, 0x6e, 0x6b, 0x6e, 0x6f, 0x77, 0x6e, 0x20, 0x73, 0x61, 0x6d, 0x70, 0x6c, 0x69, 0x6e, 0x67, 0x20, 0x64, 0x65, 0x66, 0x61, 0x75, 0x6c, 0x74, 0x73, 0x20, 0x61, 0x72, 0x65, 0x20, 0x72, 0x65, 0x6a, 0x65, 0x63, 0x74, 0x65, 0x64};

static void policy_require(bool valid) {
  int condition = static_cast<int>(valid);
  auto error = loom::buffer::root(policy_sampling_error);
  require(condition, error);
}

static ConstBytes policy_key(ConstBytes source, long long begin, long long length) {
  long long c0_i64 = 0;
  Offset origin{0};
  loom::assume(loom::predicate::range(length, 0, 9223372036854775807LL));
  Offset size = loom::offset::cast(length);
  auto* storage_ptr =
      loom::buffer::alloca<loom::memory_space::private_, 1>(size);
  Bytes storage = loom::buffer::root(storage_ptr);
  long long decoded_length =
      unescape(source, begin, length, storage, c0_i64);
  return policy_range(loom::buffer::cast<const unsigned char>(storage), c0_i64, decoded_length);
}

static void policy_overlay(ConstBytes source, bool strict, Bytes configuration) {
  Offset origin{0};
  Index c0{0};
  Index c1{1};
  int zero32 = 0;
  int one32 = 1;
  long long zero64 = 0;
  long long one64 = 1;
  int c2_i32 = 2;
  JsonMembers parsed = members(source);
  Bytes fields = parsed.fields;
  int type = parsed.type;
  long long count = parsed.count;
  bool object = type == c2_i32;
  policy_require(object);
  loom::assume(loom::predicate::range(count, 0, 2147483647LL));
  Index extent = loom::index::cast(count);
  auto fields_i64 = loom::buffer::cast<long long>(fields);
  auto records = loom::buffer::view<loom::type::dynamic, 5>(
      fields_i64, origin, loom::type::indices{extent});
  auto config_i32 = loom::buffer::cast<int>(configuration);
  auto words = loom::buffer::view<6>(config_i32, origin, {});
  auto config_f32 = loom::buffer::cast<float>(configuration);
  auto floats = loom::buffer::view<6>(config_f32, origin, {});
  Offset seed_origin{16};
  auto config_i64 = loom::buffer::cast<long long>(configuration);
  auto seed_view = loom::buffer::view<1>(config_i64, seed_origin, {});
  auto temperature_key = loom::buffer::root(policy_temperature_key);
  auto p_key = loom::buffer::root(policy_top_p_key);
  auto k_key = loom::buffer::root(policy_top_k_key);
  auto seed_key = loom::buffer::root(policy_seed_key);
  auto choice_key = loom::buffer::root(policy_tool_choice_key);
  bool request = !strict;
  int seen = zero32;
  for (Index i = c0; i < extent; i = i + c1) {
    long long key_begin = loom::view::load(records, i, Index{0});
    long long key_length = loom::view::load(records, i, Index{1});
    ConstBytes key = policy_key(source, key_begin, key_length);
    bool is_temperature = policy_equal(key, temperature_key);
    bool is_p = policy_equal(key, p_key);
    bool is_k = policy_equal(key, k_key);
    bool is_seed = policy_equal(key, seed_key);
    bool matches_choice = policy_equal(key, choice_key);
    bool is_choice = matches_choice && request;
    int tbit = is_temperature ? 1 : 0;
    int pbit = is_p ? c2_i32 : zero32;
    int c4_i32 = 4;
    int c8_i32 = 8;
    int kbit = is_k ? c4_i32 : zero32;
    int sbit = is_seed ? c8_i32 : zero32;
    int c16_i32 = 16;
    int choice_bit = is_choice ? c16_i32 : zero32;
    int a = tbit | pbit;
    int b = kbit | sbit;
    int sampling_bits = a | b;
    int bit = sampling_bits | choice_bit;
    bool known = bit != zero32;
    int duplicate = seen & bit;
    bool unique = duplicate == zero32;
    bool allowed = known || request;
    bool valid = allowed && unique;
    policy_require(valid);
    // Nullable client controls inherit the prepared defaults. Deployment
    // options remain strict, and null still participates in duplicate checks.
    long long value_type = loom::view::load(records, i, Index{4});
    long long null_type = 6;
    bool is_null = value_type == null_type;
    bool omitted = request && is_null;
    bool present = !omitted;
    bool apply = known && present;
    if (apply) {
      long long value_begin = loom::view::load(records, i, Index{2});
      long long value_length = loom::view::load(records, i, Index{3});
      if (is_choice) {
        // Only the string "none" suppresses the tool token. Other choices are
        // not permission checks on generated names or arguments.
        bool string_type = value_type == zero64;
        bool disabled = false;
        if (string_type) {
          ConstBytes value = policy_key(source, value_begin, value_length);
          auto none = loom::buffer::root(policy_tool_choice_none);
          disabled = policy_equal(value, none);
        }
        int flags = loom::view::load(words, Index{3});
        int choice_flag = disabled ? c2_i32 : zero32;
        int updated = flags | choice_flag;
        loom::view::store(updated, words, Index{3});
      } else {
        bool number = value_type == one64;
        policy_require(number);
        bool floating = is_temperature || is_p;
        if (floating) {
          double value = parse_f64(source, value_begin, value_length);
          double c0_f64 = 0.0;
          double c1_f64 = 1.0;
          double largest = 3.4028234663852886e+38;
          double smallest = 1.1754943508222875e-38;
          bool zero_value = value == c0_f64;
          bool normal = value >= smallest;
          bool finite = value <= largest;
          bool nonnegative = zero_value || normal;
          bool valid_temperature = nonnegative && finite;
          bool probability = value <= c1_f64;
          bool valid_p = normal && probability;
          bool valid = is_temperature ? valid_temperature : valid_p;
          policy_require(valid);
          float value32 = static_cast<float>(value);
          Index slot = is_temperature ? Index{0} : Index{1};
          loom::view::store(value32, floats, slot);
        } else {
          long long value = parse_i64(source, value_begin, value_length);
          if (is_seed) {
            loom::view::store(value, seed_view, Index{0});
            int flags = loom::view::load(words, Index{3});
            int explicit_seed = flags | one32;
            loom::view::store(explicit_seed, words, Index{3});
          } else {
            long long limit = 2147483647LL;
            unsigned long long uv = static_cast<unsigned long long>(value);
            unsigned long long ulimit = static_cast<unsigned long long>(limit);
            bool valid = uv <= ulimit;
            policy_require(valid);
            int value32 = static_cast<int>(value);
            loom::view::store(value32, words, Index{2});
          }
        }
      }
    }
    seen = seen | bit;
  }
}

// Source-private request packet: F32 temperature/top-p, I32 top-k/flags, and
// I64 seed. Flag bit 0 records an explicit seed; bit 1 forbids tool calls.
// Native serving code only retains and transports the bytes.
[[loom::symbol("text_request_defaults_v2")]]
Bytes text_request_defaults_v2(ConstBytes options) {
  Offset origin{0};
  Offset bytes{24};
  auto* configuration_ptr =
      loom::buffer::alloca<loom::memory_space::private_, 8>(bytes);
  Bytes configuration = loom::buffer::root(configuration_ptr);
  int zero32 = 0;
  loom::buffer::fill(zero32, configuration, origin, bytes);
  auto config_f32 = loom::buffer::cast<float>(configuration);
  auto floats = loom::buffer::view<6>(config_f32, origin, {});
  float c1_f32 = 1.0f;
  loom::view::store(c1_f32, floats, Index{1});
  JsonMembers parsed = members(options);
  Bytes fields = parsed.fields;
  int type = parsed.type;
  long long count = parsed.count;
  int object_type = 2;
  bool object = type == object_type;
  policy_require(object);
  loom::assume(loom::predicate::range(count, 0, 2147483647LL));
  Index extent = loom::index::cast(count);
  auto fields_i64 = loom::buffer::cast<long long>(fields);
  auto records = loom::buffer::view<loom::type::dynamic, 5>(
      fields_i64, origin, loom::type::indices{extent});
  Index c0{0};
  Index c1{1};
  auto sampling = loom::buffer::root(policy_sampling_key_name);
  bool seen = false;
  for (Index i = c0; i < extent; i = i + c1) {
    long long begin = loom::view::load(records, i, Index{0});
    long long length = loom::view::load(records, i, Index{1});
    ConstBytes key = policy_key(options, begin, length);
    bool is_sampling = policy_equal(key, sampling);
    policy_require(is_sampling);
    if (is_sampling) {
      bool unique = !seen;
      policy_require(unique);
      long long value_begin = loom::view::load(records, i, Index{2});
      long long value_length = loom::view::load(records, i, Index{3});
      ConstBytes value = policy_range(options, value_begin, value_length);
      policy_overlay(value, true, configuration);
    }
    seen = seen || is_sampling;
  }
  return configuration;
}

[[loom::symbol("text_request_options_v2")]]
Bytes text_request_options_v2(ConstBytes defaults, ConstBytes request,
                              long long nonce) {
  Offset origin{0};
  Offset bytes{24};
  auto* configuration_ptr =
      loom::buffer::alloca<loom::memory_space::private_, 8>(bytes);
  Bytes configuration = loom::buffer::root(configuration_ptr);
  loom::buffer::copy(defaults, origin, configuration, origin, bytes);
  policy_overlay(request, false, configuration);
  auto config_i32 = loom::buffer::cast<int>(configuration);
  auto words = loom::buffer::view<6>(config_i32, origin, {});
  int flag = loom::view::load(words, Index{3});
  int c1_i32 = 1;
  int explicit_seed = flag & c1_i32;
  int c0_i32 = 0;
  bool implicit_seed = explicit_seed == c0_i32;
  if (implicit_seed) {
    Offset seed_origin{16};
    auto config_i64 = loom::buffer::cast<long long>(configuration);
    auto seed = loom::buffer::view<1>(config_i64, seed_origin, {});
    loom::view::store(nonce, seed, Index{0});
  }
  return configuration;
}

[[loom::symbol("text_bind_request_v2")]]
void text_bind_request_v2(Bytes state, int row, ConstBytes options) {
  Offset table{40};
  Offset stride{24};
  loom::assume(loom::predicate::range(row, 0, 2147483647));
  Index row_value = loom::index::cast(row);
  Offset row_offset = loom::index::scale(row_value, stride);
  Offset target = table + row_offset;
  Offset origin{0};
  loom::buffer::copy(options, origin, state, target, stride);
}
