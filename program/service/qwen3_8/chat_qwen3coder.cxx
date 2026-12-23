// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3-Coder-Next chat control in direct C++.
//
// This is the hand-authored equivalent of what a Jinja-to-C++ lowering of the
// GGUF "tokenizer.chat_template" (6067 bytes) should emit: the template is
// rendered directly from the request, without a generic Jinja value runtime.
// The service half keeps the same XML tool protocol, streaming scanner,
// canonical completion, and input framing as the former generated control.loom.

#include "../service.h"

struct ParsedJson {
  Bytes fields;
  int type;
  long long count;
};

struct EncodeResult {
  Bytes tokens;
  long long count;
};

struct JsonField {
  long long begin;
  long long length;
  long long kind;
  bool found;
};

struct JsonValue {
  Bytes raw;
  long long kind;
  bool found;
};

struct MessageInfo {
  bool has_role_string;
  Bytes role_text;
  bool is_assistant;
  bool is_system;
  bool is_user;
  bool is_tool;
  bool calls_present;
  bool calls_nonempty;
  long long call_count;
  Bytes calls;
};

[[loom::import("json")]] ParsedJson members(ConstBytes value);
[[loom::import("json")]] long long unescape(ConstBytes source, long long offset,
                                             long long length, Bytes target,
                                             long long target_offset);
[[loom::import("json")]] double parse_f64(ConstBytes source, long long offset,
                                          long long length);
[[loom::import("input")]] void require(int condition, ConstBytes diagnostic);
[[loom::import("input")]] EncodeResult encode(ConstBytes text, int flags,
                                              long long capacity);
[[loom::import("tools")]] Bytes parse_xml(ConstBytes schemas, ConstBytes xml,
                                          long long truncated);

using ByteView =
    loom::type::view<loom::type::shape<loom::type::dynamic>,
                     const unsigned char>;
using MutableByteView =
    loom::type::view<loom::type::shape<loom::type::dynamic>, unsigned char>;

static constexpr long long kJsonString = 0;
static constexpr long long kJsonNumber = 1;
static constexpr long long kJsonObject = 2;
static constexpr long long kJsonArray = 3;
static constexpr long long kJsonTrue = 4;
static constexpr long long kJsonFalse = 5;
static constexpr long long kJsonNull = 6;
static constexpr long long kJsonUndefined = 7;
static constexpr int kJsonObjectType = 2;
static constexpr int kJsonArrayType = 3;

static ConstBytes lit(const unsigned char* data) {
  return loom::buffer::root(data);
}

static ConstBytes as_const(Bytes value) {
  return loom::buffer::cast<const unsigned char>(value);
}

static Bytes empty_bytes() {
  Offset zero{0};
  auto* pointer =
      loom::buffer::alloca<loom::memory_space::private_, 1>(zero);
  return loom::buffer::root(pointer);
}

static Offset offset_from(long long value) {
  loom::assume(loom::predicate::range(value, 0, 9223372036854775807LL));
  return loom::offset::cast(value);
}

static long long byte_length(ConstBytes value) {
  return loom::offset::cast<long long>(loom::buffer::length(value));
}

static ByteView byte_view(ConstBytes value) {
  Index extent = loom::index::cast(loom::buffer::length(value));
  return loom::buffer::view<loom::type::dynamic>(
      value, loom::type::indices{extent});
}

static MutableByteView mutable_byte_view(Bytes value) {
  Index extent = loom::index::cast(loom::buffer::length(value));
  return loom::buffer::view<loom::type::dynamic>(
      value, loom::type::indices{extent});
}

static unsigned char load_byte(ByteView view, long long position) {
  loom::assume(loom::predicate::range(position, 0, 9223372036854775807LL));
  Index at = loom::index::cast(position);
  Index bound = loom::view::dim<0>(view);
  loom::assume(loom::predicate::lt(at, bound));
  return loom::view::load(view, at);
}

static void store_byte(MutableByteView view, long long position, int value) {
  loom::assume(loom::predicate::range(position, 0, 9223372036854775807LL));
  Index at = loom::index::cast(position);
  Index bound = loom::view::dim<0>(view);
  loom::assume(loom::predicate::lt(at, bound));
  loom::view::store(static_cast<unsigned char>(value), view, at);
}

static int byte_at(ConstBytes text, long long position) {
  ByteView view = byte_view(text);
  return static_cast<int>(load_byte(view, position));
}

static bool bytes_equal(ConstBytes a, ConstBytes b) {
  Offset a_length = loom::buffer::length(a);
  Offset b_length = loom::buffer::length(b);
  if (a_length != b_length) return false;
  Offset zero{0};
  int compared = loom::buffer::compare::bytes(a, zero, b, zero, a_length);
  return compared == 0;
}

static Bytes copy_range(ConstBytes source, long long begin, long long length) {
  loom::assume(loom::predicate::range(begin, 0, 9223372036854775807LL));
  loom::assume(loom::predicate::range(length, 0, 9223372036854775807LL));
  Offset start = offset_from(begin);
  Offset size = offset_from(length);
  auto* pointer =
      loom::buffer::alloca<loom::memory_space::private_, 1>(size);
  Bytes result = loom::buffer::root(pointer);
  Offset zero{0};
  loom::buffer::copy(source, start, result, zero, size);
  return result;
}

static Bytes copy_bytes(ConstBytes source) {
  return copy_range(source, 0, byte_length(source));
}

static Bytes join2(ConstBytes a, ConstBytes b) {
  Offset a_length = loom::buffer::length(a);
  Offset b_length = loom::buffer::length(b);
  Offset total = a_length + b_length;
  auto* pointer =
      loom::buffer::alloca<loom::memory_space::private_, 1>(total);
  Bytes result = loom::buffer::root(pointer);
  Offset zero{0};
  loom::buffer::copy(a, zero, result, zero, a_length);
  loom::buffer::copy(b, zero, result, a_length, b_length);
  return result;
}

static Bytes join3(ConstBytes a, ConstBytes b, ConstBytes c) {
  return join2(as_const(join2(a, b)), c);
}

static Bytes join4(ConstBytes a, ConstBytes b, ConstBytes c, ConstBytes d) {
  return join2(as_const(join3(a, b, c)), d);
}

static void check_valid(bool condition, const unsigned char* diagnostic) {
  require(static_cast<int>(condition), lit(diagnostic));
}

// Decode one JSON string span (source bytes without surrounding quotes).
static Bytes decode_span(ConstBytes source, long long begin, long long length) {
  loom::assume(loom::predicate::range(begin, 0, 9223372036854775807LL));
  loom::assume(loom::predicate::range(length, 0, 9223372036854775807LL));
  Offset capacity = offset_from(length);
  auto* pointer =
      loom::buffer::alloca<loom::memory_space::private_, 1>(capacity);
  Bytes storage = loom::buffer::root(pointer);
  long long zero64 = 0;
  long long used = unescape(source, begin, length, storage, zero64);
  return copy_range(as_const(storage), zero64, used);
}

static Bytes value_span_copy(ConstBytes source, long long begin,
                             long long length, long long kind) {
  if (kind == kJsonString) return decode_span(source, begin, length);
  return copy_range(source, begin, length);
}

// Validate that every key in an object has a decodable JSON escape sequence.
static bool key_matches(ConstBytes source, long long begin, long long length,
                        ConstBytes key) {
  loom::assume(loom::predicate::range(begin, 0, 9223372036854775807LL));
  loom::assume(loom::predicate::range(length, 0, 9223372036854775807LL));
  bool escaped = false;
  for (long long i = 0; i < length; i = i + 1) {
    if (byte_at(source, begin + i) == 92) {
      escaped = true;
      i = length;
    }
  }
  if (!escaped) {
    long long key_length = byte_length(key);
    if (length != key_length) return false;
    Offset source_origin = offset_from(begin);
    Offset key_origin{0};
    Offset size = offset_from(length);
    return loom::buffer::compare::bytes(source, source_origin, key, key_origin,
                                        size) == 0;
  }
  Bytes decoded = decode_span(source, begin, length);
  return bytes_equal(as_const(decoded), key);
}

// Last matching JSON object member, matching native json lookup semantics.
static JsonField find_field(ConstBytes object, ConstBytes key) {
  ParsedJson table = members(object);
  long long count_value = table.count;
  loom::assume(loom::predicate::range(count_value, 0, 2147483647LL));
  Index count = loom::index::cast(count_value);
  auto fields_i64 = loom::buffer::cast<long long>(table.fields);
  auto rows = loom::buffer::view<loom::type::dynamic, 5>(
      fields_i64, Offset{0}, loom::type::indices{count});
  JsonField result{0, 0, 0, false};
  Index zero{0};
  Index one{1};
  for (Index i = zero; i < count; i = i + one) {
    loom::assume(loom::predicate::lt(i, count));
    long long key_begin = loom::view::load(rows, i, Index{0});
    long long key_length = loom::view::load(rows, i, Index{1});
    if (key_matches(object, key_begin, key_length, key)) {
      result.begin = loom::view::load(rows, i, Index{2});
      result.length = loom::view::load(rows, i, Index{3});
      result.kind = loom::view::load(rows, i, Index{4});
      result.found = true;
    }
  }
  return result;
}

static JsonValue field_value(ConstBytes object, ConstBytes key) {
  JsonField field = find_field(object, key);
  if (!field.found) return {empty_bytes(), kJsonUndefined, false};
  Bytes raw = value_span_copy(object, field.begin, field.length, field.kind);
  return {raw, field.kind, true};
}

static JsonValue member_at(ConstBytes source, ParsedJson table,
                           long long ordinal) {
  long long count_value = table.count;
  loom::assume(loom::predicate::range(count_value, 1, 2147483647LL));
  loom::assume(loom::predicate::range(ordinal, 0, 2147483647LL));
  Index count = loom::index::cast(count_value);
  Index at = loom::index::cast(ordinal);
  loom::assume(loom::predicate::lt(at, count));
  auto fields_i64 = loom::buffer::cast<long long>(table.fields);
  auto rows = loom::buffer::view<loom::type::dynamic, 5>(
      fields_i64, Offset{0}, loom::type::indices{count});
  long long begin = loom::view::load(rows, at, Index{2});
  long long length = loom::view::load(rows, at, Index{3});
  long long kind = loom::view::load(rows, at, Index{4});
  Bytes raw = value_span_copy(source, begin, length, kind);
  return {raw, kind, true};
}

static Bytes member_key(ConstBytes source, ParsedJson table, long long ordinal) {
  long long count_value = table.count;
  loom::assume(loom::predicate::range(count_value, 1, 2147483647LL));
  loom::assume(loom::predicate::range(ordinal, 0, 2147483647LL));
  Index count = loom::index::cast(count_value);
  Index at = loom::index::cast(ordinal);
  loom::assume(loom::predicate::lt(at, count));
  auto fields_i64 = loom::buffer::cast<long long>(table.fields);
  auto rows = loom::buffer::view<loom::type::dynamic, 5>(
      fields_i64, Offset{0}, loom::type::indices{count});
  long long begin = loom::view::load(rows, at, Index{0});
  long long length = loom::view::load(rows, at, Index{1});
  return decode_span(source, begin, length);
}

static bool json_truth(JsonValue value) {
  if (!value.found) return false;
  if (value.kind == kJsonString) {
    return byte_length(as_const(value.raw)) > 0;
  }
  if (value.kind == kJsonObject || value.kind == kJsonArray) {
    ParsedJson table = members(as_const(value.raw));
    return table.count > 0;
  }
  if (value.kind == kJsonNumber) {
    long long length = byte_length(as_const(value.raw));
    double number = parse_f64(as_const(value.raw), 0, length);
    return number != 0.0;
  }
  return value.kind == kJsonTrue;
}

static Bytes json_quote(ConstBytes text) {
  ByteView view = byte_view(text);
  long long size = byte_length(text);
  long long capacity = 2;
  for (long long i = 0; i < size; i = i + 1) {
    int byte = static_cast<int>(load_byte(view, i));
    bool short_escape =
        byte == 34 || byte == 92 || byte == 8 || byte == 9 || byte == 10 ||
        byte == 12 || byte == 13;
    if (short_escape) {
      capacity = capacity + 2;
    } else if (byte < 32) {
      capacity = capacity + 6;
    } else {
      capacity = capacity + 1;
    }
  }
  Offset output_bytes = offset_from(capacity);
  auto* pointer =
      loom::buffer::alloca<loom::memory_space::private_, 1>(output_bytes);
  Bytes output = loom::buffer::root(pointer);
  MutableByteView output_view = mutable_byte_view(output);
  long long position = 0;
  store_byte(output_view, position, 34);
  position = position + 1;
  for (long long i = 0; i < size; i = i + 1) {
    int byte = static_cast<int>(load_byte(view, i));
    if (byte == 34 || byte == 92) {
      store_byte(output_view, position, 92);
      position = position + 1;
      store_byte(output_view, position, byte);
      position = position + 1;
    } else if (byte == 8 || byte == 9 || byte == 10 || byte == 12 ||
               byte == 13) {
      int escaped = 98;
      if (byte == 9) escaped = 116;
      if (byte == 10) escaped = 110;
      if (byte == 12) escaped = 102;
      if (byte == 13) escaped = 114;
      store_byte(output_view, position, 92);
      position = position + 1;
      store_byte(output_view, position, escaped);
      position = position + 1;
    } else if (byte < 32) {
      int high = byte >> 4;
      int low = byte & 15;
      int high_char = high < 10 ? 48 + high : 97 + high - 10;
      int low_char = low < 10 ? 48 + low : 97 + low - 10;
      store_byte(output_view, position, 92);
      store_byte(output_view, position + 1, 117);
      store_byte(output_view, position + 2, 48);
      store_byte(output_view, position + 3, 48);
      store_byte(output_view, position + 4, high_char);
      store_byte(output_view, position + 5, low_char);
      position = position + 6;
    } else {
      store_byte(output_view, position, byte);
      position = position + 1;
    }
  }
  store_byte(output_view, position, 34);
  return output;
}

static Bytes canonical_number(ConstBytes raw) {
  if (bytes_equal(raw, lit(loom::buffer::constant("-0")))) {
    return copy_bytes(lit(loom::buffer::constant("0")));
  }
  return copy_bytes(raw);
}

static Bytes value_tojson(JsonValue value);

static Bytes object_tojson(ConstBytes object) {
  ParsedJson table = members(object);
  long long count = table.count;
  if (count == 0) return copy_bytes(lit(loom::buffer::constant("{}")));
  ParsedJson copy = table;
  Bytes result = copy_bytes(lit(loom::buffer::constant("{")));
  for (long long i = 0; i < count; i = i + 1) {
    if (i != 0) {
      result = join2(as_const(result), lit(loom::buffer::constant(", ")));
    }
    Bytes key = member_key(object, copy, i);
    JsonValue item = member_at(object, copy, i);
    result = join2(as_const(result), as_const(json_quote(as_const(key))));
    result = join2(as_const(result), lit(loom::buffer::constant(": ")));
    result = join2(as_const(result), as_const(value_tojson(item)));
  }
  return join2(as_const(result), lit(loom::buffer::constant("}")));
}

static Bytes array_tojson(ConstBytes array) {
  ParsedJson table = members(array);
  long long count = table.count;
  if (count == 0) return copy_bytes(lit(loom::buffer::constant("[]")));
  ParsedJson copy = table;
  Bytes result = copy_bytes(lit(loom::buffer::constant("[")));
  for (long long i = 0; i < count; i = i + 1) {
    if (i != 0) {
      result = join2(as_const(result), lit(loom::buffer::constant(", ")));
    }
    JsonValue item = member_at(array, copy, i);
    result = join2(as_const(result), as_const(value_tojson(item)));
  }
  return join2(as_const(result), lit(loom::buffer::constant("]")));
}

static Bytes value_tojson(JsonValue value) {
  if (value.kind == kJsonString) return json_quote(as_const(value.raw));
  if (value.kind == kJsonNumber) return canonical_number(as_const(value.raw));
  if (value.kind == kJsonObject) return object_tojson(as_const(value.raw));
  if (value.kind == kJsonArray) return array_tojson(as_const(value.raw));
  if (value.kind == kJsonTrue) {
    return copy_bytes(lit(loom::buffer::constant("true")));
  }
  if (value.kind == kJsonFalse) {
    return copy_bytes(lit(loom::buffer::constant("false")));
  }
  if (value.kind == kJsonNull) {
    return copy_bytes(lit(loom::buffer::constant("null")));
  }
  return empty_bytes();
}

static Bytes value_string(JsonValue value) {
  if (value.kind == kJsonString) return value.raw;
  if (value.kind == kJsonNumber) return canonical_number(as_const(value.raw));
  if (value.kind == kJsonTrue) {
    return copy_bytes(lit(loom::buffer::constant("True")));
  }
  if (value.kind == kJsonFalse) {
    return copy_bytes(lit(loom::buffer::constant("False")));
  }
  if (value.kind == kJsonNull) {
    return copy_bytes(lit(loom::buffer::constant("None")));
  }
  if (value.kind == kJsonUndefined) return empty_bytes();
  return copy_bytes(as_const(value.raw));
}

static Bytes value_display(JsonValue value) {
  if (value.kind == kJsonString) return value.raw;
  if (value.kind == kJsonObject || value.kind == kJsonArray) {
    return value_tojson(value);
  }
  return value_string(value);
}

// UTF8 whitespace width matching the shared source trim helper (Python strip
// whitespace subset admitted by HF chat templates).
static long long whitespace_width(ConstBytes text, long long position) {
  long long size = byte_length(text);
  int first = byte_at(text, position);
  if ((first >= 9 && first <= 13) || (first >= 28 && first <= 32)) return 1;
  long long remaining = size - position;
  if (remaining >= 2) {
    int second = byte_at(text, position + 1);
    if (first == 194 && (second == 133 || second == 160)) return 2;
    if (remaining >= 3) {
      int third = byte_at(text, position + 2);
      if (first == 225 && second == 154 && third == 128) return 3;
      if (first == 226 && second == 128 && third >= 128 && third <= 138) {
        return 3;
      }
      if (first == 226 && second == 129 && third == 159) return 3;
      if (first == 226 && second == 128 &&
          (third == 168 || third == 169 || third == 175)) {
        return 3;
      }
      if (first == 227 && second == 128 && third == 128) return 1 + 2;
    }
  }
  return 0;
}

static Bytes trim_text(ConstBytes text) {
  long long size = byte_length(text);
  long long begin = 0;
  bool scanning = true;
  while (scanning && begin < size) {
    long long width = whitespace_width(text, begin);
    if (width == 0) {
      scanning = false;
    } else {
      begin = begin + width;
    }
  }
  long long end = begin;
  long long position = begin;
  while (position < size) {
    long long width = whitespace_width(text, position);
    if (width == 0) {
      position = position + 1;
      end = position;
    } else {
      position = position + width;
    }
  }
  return copy_range(text, begin, end - begin);
}

static Bytes value_trim(JsonValue value) {
  Bytes text = value_string(value);
  return trim_text(as_const(text));
}

static bool key_is_handled(ConstBytes key, ConstBytes a, ConstBytes b,
                           ConstBytes c, ConstBytes d, long long count) {
  bool matched = false;
  if (count > 0 && bytes_equal(key, a)) matched = true;
  if (count > 1 && bytes_equal(key, b)) matched = true;
  if (count > 2 && bytes_equal(key, c)) matched = true;
  if (count > 3 && bytes_equal(key, d)) matched = true;
  return matched;
}

static Bytes render_extra_keys(JsonValue object, ConstBytes handled_a,
                               ConstBytes handled_b, ConstBytes handled_c,
                               ConstBytes handled_d, long long handled_count) {
  if (object.kind != kJsonObject) return empty_bytes();
  ConstBytes raw = as_const(object.raw);
  ParsedJson table = members(raw);
  long long count = table.count;
  ParsedJson copy = table;
  Bytes result = empty_bytes();
  for (long long i = 0; i < count; i = i + 1) {
    Bytes key = member_key(raw, copy, i);
    if (key_is_handled(as_const(key), handled_a, handled_b, handled_c,
                       handled_d, handled_count)) {
      // handled members do not render
    } else {
      JsonValue item = member_at(raw, copy, i);
      Bytes displayed =
          item.kind == kJsonString ? item.raw : value_tojson(item);
      result =
          join2(as_const(result), lit(loom::buffer::constant("\n<")));
      result = join2(as_const(result), as_const(key));
      result =
          join2(as_const(result), lit(loom::buffer::constant(">")));
      result = join2(as_const(result), as_const(displayed));
      result =
          join2(as_const(result), lit(loom::buffer::constant("</")));
      result = join2(as_const(result), as_const(key));
      result =
          join2(as_const(result), lit(loom::buffer::constant(">")));
    }
  }
  return result;
}

static Bytes render_tool_schema(JsonValue tool_value) {
  ConstBytes empty_key = lit(loom::buffer::constant(""));
  JsonValue tool = tool_value;
  if (tool.kind == kJsonObject) {
    JsonValue function = field_value(
        as_const(tool.raw), lit(loom::buffer::constant("function")));
    if (function.found) tool = function;
  }
  bool is_object = tool.kind == kJsonObject;
  ConstBytes tool_raw =
      is_object ? as_const(tool.raw) : lit(loom::buffer::constant("{}"));
  Bytes name = empty_bytes();
  if (is_object) {
    JsonValue name_value =
        field_value(tool_raw, lit(loom::buffer::constant("name")));
    name = value_display(name_value);
  }
  Bytes result = join4(lit(loom::buffer::constant("\n<function>\n<name>")),
                       as_const(name),
                       lit(loom::buffer::constant("</name>")), empty_key);
  if (is_object) {
    JsonValue description =
        field_value(tool_raw, lit(loom::buffer::constant("description")));
    if (description.found) {
      Bytes trimmed = value_trim(description);
      result = join2(as_const(result),
                     lit(loom::buffer::constant("\n<description>")));
      result = join2(as_const(result), as_const(trimmed));
      result = join2(as_const(result),
                     lit(loom::buffer::constant("</description>")));
    }
  }
  result =
      join2(as_const(result), lit(loom::buffer::constant("\n<parameters>")));
  if (is_object) {
    JsonValue parameters =
        field_value(tool_raw, lit(loom::buffer::constant("parameters")));
    if (parameters.kind == kJsonObject) {
      ConstBytes params_raw = as_const(parameters.raw);
      JsonValue properties =
          field_value(params_raw, lit(loom::buffer::constant("properties")));
      if (properties.kind == kJsonObject) {
        ConstBytes props_raw = as_const(properties.raw);
        ParsedJson props_table = members(props_raw);
        long long props_count = props_table.count;
        ParsedJson props_copy = props_table;
        for (long long i = 0; i < props_count; i = i + 1) {
          Bytes param_name = member_key(props_raw, props_copy, i);
          JsonValue fields = member_at(props_raw, props_copy, i);
          result = join2(
              as_const(result),
              lit(loom::buffer::constant("\n<parameter>\n<name>")));
          result = join2(as_const(result), as_const(param_name));
          result = join2(as_const(result),
                         lit(loom::buffer::constant("</name>")));
          if (fields.kind == kJsonObject) {
            ConstBytes fields_raw = as_const(fields.raw);
            JsonValue type =
                field_value(fields_raw, lit(loom::buffer::constant("type")));
            if (type.found) {
              Bytes type_text = value_string(type);
              result = join2(as_const(result),
                             lit(loom::buffer::constant("\n<type>")));
              result = join2(as_const(result), as_const(type_text));
              result = join2(as_const(result),
                             lit(loom::buffer::constant("</type>")));
            }
            JsonValue field_description = field_value(
                fields_raw,
                lit(loom::buffer::constant("description")));
            if (field_description.found) {
              Bytes trimmed = value_trim(field_description);
              result = join2(
                  as_const(result),
                  lit(loom::buffer::constant("\n<description>")));
              result = join2(as_const(result), as_const(trimmed));
              result = join2(as_const(result),
                             lit(loom::buffer::constant("</description>")));
            }
            result = join2(
                as_const(result),
                as_const(render_extra_keys(
                    fields, lit(loom::buffer::constant("name")),
                    lit(loom::buffer::constant("type")),
                    lit(loom::buffer::constant("description")), empty_key, 3)));
          }
          result = join2(as_const(result),
                         lit(loom::buffer::constant("\n</parameter>")));
        }
      }
      result = join2(
          as_const(result),
          as_const(render_extra_keys(
              parameters, lit(loom::buffer::constant("type")),
              lit(loom::buffer::constant("properties")), empty_key,
              empty_key, 2)));
    }
  }
  result =
      join2(as_const(result), lit(loom::buffer::constant("\n</parameters>")));
  if (is_object) {
    result = join2(
        as_const(result),
        as_const(render_extra_keys(
            tool, lit(loom::buffer::constant("type")),
            lit(loom::buffer::constant("name")),
            lit(loom::buffer::constant("description")),
            lit(loom::buffer::constant("parameters")), 4)));
  }
  result =
      join2(as_const(result), lit(loom::buffer::constant("\n</function>")));
  return result;
}

static bool tools_active(JsonValue tools) {
  if (!tools.found) return false;
  if (tools.kind == kJsonArray || tools.kind == kJsonObject) {
    ParsedJson table = members(as_const(tools.raw));
    return table.count > 0;
  }
  if (tools.kind == kJsonString) {
    return byte_length(as_const(tools.raw)) > 0;
  }
  return false;
}

static Bytes render_system_and_tools(JsonValue tools, bool has_system,
                                     ConstBytes system_text) {
  bool active = tools_active(tools);
  Bytes result = empty_bytes();
  if (has_system) {
    result = join3(
        as_const(result),
        lit(loom::buffer::constant("<|im_start|>system\n")), system_text);
  } else if (active) {
    result = join2(
        as_const(result),
        lit(loom::buffer::constant(
            "<|im_start|>system\nYou are Qwen, a helpful AI assistant that can "
            "interact with a computer to solve tasks.")));
  }
  if (active) {
    result = join2(
        as_const(result),
        lit(loom::buffer::constant(
            "\n\n# Tools\n\nYou have access to the following functions:\n\n"
            "<tools>")));
    if (tools.kind == kJsonArray) {
      ConstBytes tools_raw = as_const(tools.raw);
      ParsedJson tools_table = members(tools_raw);
      long long tools_count = tools_table.count;
      ParsedJson tools_copy = tools_table;
      for (long long i = 0; i < tools_count; i = i + 1) {
        JsonValue tool = member_at(tools_raw, tools_copy, i);
        Bytes rendered = render_tool_schema(tool);
        result = join2(as_const(result), as_const(rendered));
      }
    }
    result = join2(
        as_const(result),
        lit(loom::buffer::constant(
            "\n</tools>\n\nIf you choose to call a function ONLY reply in the "
            "following format with NO suffix:\n\n<tool_call>\n<function="
            "example_function_name>\n<parameter=example_parameter_1>\nvalue_1"
            "\n</parameter>\n<parameter=example_parameter_2>\nThis is the "
            "value for the second parameter\nthat can span\nmultiple lines\n"
            "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:"
            "\n- Function calls MUST follow the specified format: an inner "
            "<function=...></function> block must be nested within "
            "<tool_call></tool_call> XML tags\n- Required parameters MUST be "
            "specified\n- You may provide optional reasoning for your function "
            "call in natural language BEFORE the function call, but NOT after"
            "\n- If there is no function call available, answer the question "
            "like normal with your current knowledge and do not tell the user "
            "about function calls\n</IMPORTANT>")));
  }
  if (has_system || active) {
    result = join2(as_const(result),
                   lit(loom::buffer::constant("<|im_end|>\n")));
  }
  return result;
}

static MessageInfo inspect_message(ConstBytes message) {
  ParsedJson message_table = members(message);
  check_valid(message_table.type == kJsonObjectType,
              loom::buffer::constant("invalid source-driven request bindings"));
  JsonValue role = field_value(message, lit(loom::buffer::constant("role")));
  bool has_role = role.found && role.kind == kJsonString;
  Bytes role_text = has_role ? role.raw : empty_bytes();
  MessageInfo info;
  info.has_role_string = has_role;
  info.role_text = role_text;
  info.is_assistant = has_role &&
                      bytes_equal(as_const(role_text),
                                  lit(loom::buffer::constant("assistant")));
  info.is_system = has_role &&
                   bytes_equal(as_const(role_text),
                               lit(loom::buffer::constant("system")));
  info.is_user = has_role &&
                 bytes_equal(as_const(role_text),
                             lit(loom::buffer::constant("user")));
  info.is_tool = has_role &&
                 bytes_equal(as_const(role_text),
                             lit(loom::buffer::constant("tool")));
  JsonField calls_field =
      find_field(message, lit(loom::buffer::constant("tool_calls")));
  info.calls_present = calls_field.found;
  info.calls_nonempty = false;
  info.call_count = 0;
  info.calls = empty_bytes();
  if (calls_field.found) {
    check_valid(calls_field.kind == kJsonArray,
                loom::buffer::constant("invalid source-driven request bindings"));
    Bytes calls_raw = copy_range(message, calls_field.begin, calls_field.length);
    ParsedJson calls_table = members(as_const(calls_raw));
    check_valid(calls_table.type == kJsonArrayType,
                loom::buffer::constant("invalid source-driven request bindings"));
    long long count = calls_table.count;
    for (long long i = 0; i < count; i = i + 1) {
      JsonValue call = member_at(as_const(calls_raw), calls_table, i);
      check_valid(call.kind == kJsonObject,
                  loom::buffer::constant("invalid source-driven request bindings"));
    }
    info.calls_nonempty = count > 0;
    info.call_count = count;
    info.calls = calls_raw;
  }
  return info;
}

static Bytes normalize_content(ConstBytes message) {
  JsonValue content = field_value(message, lit(loom::buffer::constant("content")));
  if (!content.found) return empty_bytes();
  if (content.kind == kJsonString) return content.raw;
  if (content.kind == kJsonNull) return empty_bytes();
  check_valid(content.kind == kJsonArray,
              loom::buffer::constant("invalid generated input request"));
  ConstBytes array_raw = as_const(content.raw);
  ParsedJson table = members(array_raw);
  long long count = table.count;
  ParsedJson copy = table;
  Bytes joined = empty_bytes();
  for (long long i = 0; i < count; i = i + 1) {
    JsonValue part = member_at(array_raw, copy, i);
    check_valid(part.kind == kJsonObject,
                loom::buffer::constant("invalid generated input request"));
    JsonValue text = field_value(as_const(part.raw),
                                 lit(loom::buffer::constant("text")));
    check_valid(text.found && text.kind == kJsonString,
                loom::buffer::constant("invalid generated input request"));
    JsonValue type = field_value(as_const(part.raw),
                                 lit(loom::buffer::constant("type")));
    if (type.found && type.kind == kJsonString) {
      check_valid(bytes_equal(as_const(type.raw),
                              lit(loom::buffer::constant("text"))),
                  loom::buffer::constant("invalid generated input request"));
    }
    joined = join2(as_const(joined), as_const(text.raw));
  }
  return joined;
}

static Bytes assistant_call_content(ConstBytes message) {
  JsonValue content = field_value(message, lit(loom::buffer::constant("content")));
  if (content.found && content.kind == kJsonString) {
    Bytes trimmed = trim_text(as_const(content.raw));
    if (byte_length(as_const(trimmed)) > 0) return trimmed;
  }
  return empty_bytes();
}

static Bytes render_assistant_calls(MessageInfo info, ConstBytes content) {
  Bytes result =
      copy_bytes(lit(loom::buffer::constant("<|im_start|>assistant")));
  if (byte_length(content) > 0) {
    result = join2(as_const(result), lit(loom::buffer::constant("\n")));
    result = join2(as_const(result), content);
    result = join2(as_const(result), lit(loom::buffer::constant("\n")));
  }
  ConstBytes calls_raw = as_const(info.calls);
  ParsedJson calls_table = members(calls_raw);
  for (long long i = 0; i < info.call_count; i = i + 1) {
    JsonValue call = member_at(calls_raw, calls_table, i);
    check_valid(call.kind == kJsonObject,
                loom::buffer::constant("invalid source-driven request bindings"));
    JsonValue function = field_value(
        as_const(call.raw), lit(loom::buffer::constant("function")));
    check_valid(function.found && function.kind == kJsonObject,
                loom::buffer::constant("invalid source-driven request bindings"));
    JsonValue arguments_string = field_value(
        as_const(function.raw), lit(loom::buffer::constant("arguments")));
    check_valid(arguments_string.found && arguments_string.kind == kJsonString,
                loom::buffer::constant("invalid source-driven request bindings"));
    ParsedJson arguments_table = members(as_const(arguments_string.raw));
    check_valid(arguments_table.type == kJsonObjectType,
                loom::buffer::constant("invalid source-driven request bindings"));
    JsonValue name = field_value(as_const(function.raw),
                                 lit(loom::buffer::constant("name")));
    Bytes name_text = value_display(name);
    result = join3(
        as_const(result),
        lit(loom::buffer::constant("\n<tool_call>\n<function=")),
        as_const(name_text));
    result = join2(as_const(result), lit(loom::buffer::constant(">\n")));
    long long argument_count = arguments_table.count;
    ParsedJson arguments_copy = arguments_table;
    ConstBytes arguments_raw = as_const(arguments_string.raw);
    for (long long j = 0; j < argument_count; j = j + 1) {
      Bytes key = member_key(arguments_raw, arguments_copy, j);
      JsonValue item = member_at(arguments_raw, arguments_copy, j);
      Bytes rendered =
          item.kind == kJsonString ? item.raw : value_tojson(item);
      result = join3(as_const(result),
                     lit(loom::buffer::constant("<parameter=")), as_const(key));
      result = join2(as_const(result), lit(loom::buffer::constant(">\n")));
      result = join2(as_const(result), as_const(rendered));
      result = join2(as_const(result),
                     lit(loom::buffer::constant("\n</parameter>\n")));
    }
    result =
        join2(as_const(result),
              lit(loom::buffer::constant("</function>\n</tool_call>")));
  }
  result = join2(as_const(result), lit(loom::buffer::constant("<|im_end|>\n")));
  return result;
}

static bool role_is_tool_at(ConstBytes messages, ParsedJson table,
                            long long ordinal) {
  JsonValue message = member_at(messages, table, ordinal);
  check_valid(message.kind == kJsonObject,
              loom::buffer::constant("invalid source-driven request bindings"));
  JsonValue role = field_value(as_const(message.raw),
                               lit(loom::buffer::constant("role")));
  return role.found && role.kind == kJsonString &&
         bytes_equal(as_const(role.raw), lit(loom::buffer::constant("tool")));
}

static bool read_generation_prompt(ConstBytes request) {
  bool value = true;
  JsonValue request_prompt =
      field_value(request, lit(loom::buffer::constant("add_generation_prompt")));
  if (request_prompt.found) value = json_truth(request_prompt);
  JsonValue options =
      field_value(request, lit(loom::buffer::constant("model_options")));
  if (options.found) {
    check_valid(options.kind == kJsonObject,
                loom::buffer::constant("invalid source-driven request bindings"));
    JsonValue option_prompt = field_value(
        as_const(options.raw),
        lit(loom::buffer::constant("add_generation_prompt")));
    if (option_prompt.found) value = json_truth(option_prompt);
  }
  return value;
}

// Direct lowering of the Qwen3-Coder template:
//   render_extra_keys()  -> template macro render_extra_keys
//   render_tool_schema() -> <tools> function/parameter entries
//   inspect_message()    -> request message adaptation and shape checks
//   render_prompt()      -> system block, tool block, history, generation prompt
static Bytes render_prompt(ConstBytes request) {
  ParsedJson request_table = members(request);
  check_valid(request_table.type == kJsonObjectType,
              loom::buffer::constant("invalid source-driven request bindings"));
  JsonValue messages_value =
      field_value(request, lit(loom::buffer::constant("messages")));
  check_valid(messages_value.found && messages_value.kind == kJsonArray,
              loom::buffer::constant("invalid source-driven request bindings"));
  JsonValue tools_value =
      field_value(request, lit(loom::buffer::constant("tools")));
  bool add_generation_prompt = read_generation_prompt(request);
  ConstBytes messages_raw = as_const(messages_value.raw);
  ParsedJson messages_table = members(messages_raw);
  long long message_count = messages_table.count;
  bool first_is_system = false;
  Bytes system_text = empty_bytes();
  if (message_count > 0) {
    JsonValue first_message = member_at(messages_raw, messages_table, 0);
    check_valid(first_message.kind == kJsonObject,
                loom::buffer::constant(
                    "invalid source-driven request bindings"));
    MessageInfo first = inspect_message(as_const(first_message.raw));
    first_is_system = first.is_system;
    if (first_is_system) {
      system_text = normalize_content(as_const(first_message.raw));
    }
  }
  Bytes result =
      render_system_and_tools(tools_value, first_is_system, as_const(system_text));
  long long start = first_is_system ? 1 : 0;
  for (long long i = start; i < message_count; i = i + 1) {
    JsonValue message = member_at(messages_raw, messages_table, i);
    check_valid(message.kind == kJsonObject,
                loom::buffer::constant("invalid source-driven request bindings"));
    MessageInfo info = inspect_message(as_const(message.raw));
    if (info.is_assistant && info.calls_present && info.calls_nonempty) {
      Bytes content = assistant_call_content(as_const(message.raw));
      Bytes rendered =
          render_assistant_calls(info, as_const(content));
      result = join2(as_const(result), as_const(rendered));
    } else if (info.is_tool) {
      bool has_previous = i > start;
      bool previous_is_tool =
          has_previous ? role_is_tool_at(messages_raw, messages_table, i - 1)
                       : false;
      bool is_last = i + 1 == message_count;
      bool next_is_tool =
          is_last ? false
                  : role_is_tool_at(messages_raw, messages_table, i + 1);
      if (has_previous && !previous_is_tool) {
        result = join2(as_const(result),
                       lit(loom::buffer::constant("<|im_start|>user")));
      }
      Bytes content = normalize_content(as_const(message.raw));
      result = join3(as_const(result),
                     lit(loom::buffer::constant("\n<tool_response>\n")),
                     as_const(content));
      result = join2(as_const(result),
                     lit(loom::buffer::constant("\n</tool_response>")));
      if ((!is_last && !next_is_tool) || is_last) {
        result = join2(as_const(result), lit(loom::buffer::constant("<|im_end|>\n")));
      }
    } else {
      Bytes role_text =
          info.has_role_string ? info.role_text : empty_bytes();
      Bytes content = normalize_content(as_const(message.raw));
      result = join3(as_const(result),
                     lit(loom::buffer::constant("<|im_start|>")),
                     as_const(role_text));
      result = join2(as_const(result), lit(loom::buffer::constant("\n")));
      result = join2(as_const(result), as_const(content));
      result = join2(as_const(result), lit(loom::buffer::constant("<|im_end|>\n")));
    }
  }
  if (add_generation_prompt) {
    result =
        join2(as_const(result), lit(loom::buffer::constant("<|im_start|>assistant\n")));
  }
  return result;
}

// ---------------------------------------------------------------------------
// Public text-v2 chat policy exports.

PrepareInputResult prepare_input(Bytes text, Bytes media,
                                 long long media_count, int format,
                                 int boundary, long long capacity);
ChatBeginResult chat_begin(Bytes request, Bytes tools);
ChatMessageResult chat_message(Bytes raw, Bytes role, Bytes content,
                               Bytes parts, Bytes frames, Bytes reasoning,
                               Bytes calls, long long state, long long ordinal,
                               long long fields, long long part_count);
ChatEndResult chat_end(long long state);
OutputNextResult output_next(Bytes response, long long previous,
                             long long state, int phase);
Bytes parse_tools(Bytes schemas, Bytes response, long long truncated);
CompleteTextResult complete_text(Bytes prompt, Bytes response, Bytes content,
                                 Bytes reasoning, Bytes tools,
                                 long long initial_state,
                                 long long final_state);
RenderToolResult render_tool(Bytes name, Bytes arguments, long long ordinal);
ReasoningResult chat_reasoning();
ImageLimitsResult chat_image_limits();

ChatBeginResult chat_begin(Bytes request, Bytes tools) {
  (void)tools;
  Bytes rendered = render_prompt(as_const(request));
  bool generation_prompt = read_generation_prompt(as_const(request));
  long long format = generation_prompt ? 1 : 0;
  long long state =
      static_cast<long long>((static_cast<unsigned long long>(format) << 32) |
                             1ULL);
  return {rendered, state};
}

ChatMessageResult chat_message(Bytes raw, Bytes role, Bytes content,
                               Bytes parts, Bytes frames, Bytes reasoning,
                               Bytes calls, long long state, long long ordinal,
                               long long fields, long long part_count) {
  (void)raw;
  (void)role;
  (void)content;
  (void)parts;
  (void)frames;
  (void)reasoning;
  (void)calls;
  (void)ordinal;
  (void)fields;
  (void)part_count;
  Bytes empty = empty_bytes();
  return {empty, state, empty, 0};
}

ChatEndResult chat_end(long long state) {
  Bytes empty = empty_bytes();
  return {empty, state};
}

ReasoningResult chat_reasoning() { return {0, 0, 0}; }

ImageLimitsResult chat_image_limits() { return {0, 0, 0, 0, 0}; }

static long long output_match(ConstBytes text, long long at,
                              ConstBytes marker) {
  long long length = byte_length(text);
  long long marker_length = byte_length(marker);
  if (marker_length == 0) return 0;
  if (at < 0 || at > length) return 0;
  long long remaining = length - at;
  long long count = remaining < marker_length ? remaining : marker_length;
  Offset zero{0};
  Offset text_offset = offset_from(at);
  Offset size = offset_from(count);
  int compared =
      loom::buffer::compare::bytes(text, text_offset, marker, zero, size);
  if (compared != 0) return 0;
  return remaining < marker_length ? 1 : 2;
}

static long long visible_end(ConstBytes response, long long start,
                             ConstBytes marker, bool streaming) {
  ByteView view = byte_view(response);
  long long size = byte_length(response);
  long long position = start;
  bool active = true;
  while (active && position < size) {
    long long matched = output_match(response, position, marker);
    bool complete = matched == 2;
    bool prefix = matched != 0;
    bool pending = prefix && streaming;
    int byte = static_cast<int>(load_byte(view, position));
    long long width = 1;
    if (byte >= 240) {
      width = 4;
    } else if (byte >= 224) {
      width = 3;
    } else if (byte >= 192) {
      width = 2;
    }
    bool valid_lead = byte < 248;
    bool short_utf8 = size - position < width;
    bool utf_pending = short_utf8 && valid_lead && streaming;
    bool stop = complete || pending || utf_pending;
    if (stop) {
      active = false;
    } else {
      position = position + 1;
    }
  }
  return position;
}

OutputNextResult output_next(Bytes response, long long previous,
                             long long state, int phase) {
  long long size = byte_length(as_const(response));
  bool valid_cursor = previous >= 0 &&
                      static_cast<unsigned long long>(previous) <=
                          static_cast<unsigned long long>(size);
  check_valid(valid_cursor, loom::buffer::constant("invalid generated output"));
  bool valid_phase = phase == 0 || phase == 1;
  check_valid(valid_phase, loom::buffer::constant("invalid generated output"));
  long long format = static_cast<long long>(
      static_cast<unsigned long long>(state) >> 32);
  bool valid_format = format == 0 || format == 1;
  check_valid(valid_format, loom::buffer::constant("invalid generated output"));
  long long raw_mode = state & 7;
  bool reserved_zero = (state & 224) == 0;
  check_valid(reserved_zero, loom::buffer::constant("invalid generated output"));
  bool valid_mode = raw_mode >= 1 && raw_mode <= 5;
  check_valid(valid_mode, loom::buffer::constant("invalid generated output"));
  ConstBytes tool_marker = lit(loom::buffer::constant("<tool_call>"));
  bool streaming = phase == 0;
  long long start = previous;
  long long end = start;
  long long mode = 1;
  if (raw_mode == 3) {
    long long open_match = output_match(as_const(response), start, lit(loom::buffer::constant("")));
    bool full = open_match == 2;
    bool partial = open_match == 1;
    bool wait = partial && streaming;
    if (full) {
      end = start;
      mode = 4;
    } else if (wait) {
      end = start;
      mode = 3;
    } else {
      mode = 1;
      end = visible_end(as_const(response), start, tool_marker, streaming);
    }
  } else {
    bool opening = raw_mode == 4;
    bool closing = raw_mode == 5;
    bool framing = opening || closing;
    long long active_mode = opening ? 2 : 1;
    mode = framing ? active_mode : raw_mode;
    end = visible_end(as_const(response), start, tool_marker, streaming);
  }
  long long kind = 0;
  if (end != start) {
    kind = mode;
  } else {
    kind = 0;
  }
  long long metadata = (state & static_cast<long long>(0xffffffff00000000ULL)) |
                       (state & 24);
  long long packed = metadata | mode;
  bool advanced = end != start;
  long long next_state = advanced ? packed : state;
  return {kind, previous, end, next_state};
}

static long long skip_output_space(ConstBytes text, long long start) {
  ByteView view = byte_view(text);
  long long size = byte_length(text);
  long long position = start;
  bool active = true;
  while (active && position < size) {
    int byte = static_cast<int>(load_byte(view, position));
    bool space = byte == 32 || (byte >= 9 && byte <= 13);
    if (!space) {
      active = false;
    } else {
      position = position + 1;
    }
  }
  return position;
}

static bool marker_at(ConstBytes text, long long at, ConstBytes marker) {
  long long length = byte_length(text);
  long long marker_length = byte_length(marker);
  bool fits_at = at >= 0 && at <= length;
  bool fits = marker_length <= length - at;
  bool valid = fits_at && fits;
  if (!valid) return false;
  Offset zero{0};
  Offset start = offset_from(at);
  Offset size = offset_from(marker_length);
  return loom::buffer::compare::bytes(text, start, marker, zero, size) == 0;
}

static long long expect_marker(ConstBytes text, long long at, long long limit,
                               ConstBytes marker) {
  bool nonempty = byte_length(marker) != 0;
  bool valid_limit = limit <= byte_length(text) && at <= limit;
  bool fits = byte_length(marker) <= limit - at;
  bool matched = marker_at(text, at, marker);
  bool valid = nonempty && valid_limit && fits && matched;
  check_valid(valid, loom::buffer::constant("invalid generated output"));
  return at + byte_length(marker);
}

static long long find_marker(ConstBytes text, long long start,
                             ConstBytes marker) {
  long long size = byte_length(text);
  long long position = start;
  bool found = false;
  while (!found && position < size) {
    if (marker_at(text, position, marker)) {
      found = true;
    } else {
      position = position + 1;
    }
  }
  check_valid(found, loom::buffer::constant("invalid generated output"));
  return position;
}


static void check_no_collision(ConstBytes value, ConstBytes marker) {
  long long size = byte_length(value);
  long long position = 0;
  bool found = false;
  while (!found && position < size) {
    if (marker_at(value, position, marker)) {
      found = true;
    } else {
      position = position + 1;
    }
  }
  check_valid(!found, loom::buffer::constant("invalid generated output"));
}

static void check_tagged_name(ConstBytes name) {
  check_no_collision(name, lit(loom::buffer::constant(">")));
}

static Bytes unframe_newline(Bytes value) {
  long long length = byte_length(as_const(value));
  long long begin = 0;
  if (marker_at(as_const(value), 0, lit(loom::buffer::constant("\n")))) {
    begin = 1;
  }
  long long end = length;
  if (length - begin >= 1 &&
      marker_at(as_const(value), length - 1, lit(loom::buffer::constant("\n")))) {
    end = length - 1;
  }
  return copy_range(as_const(value), begin, end - begin);
}

static Bytes canonical_tagged_begin(Bytes name) {
  check_tagged_name(as_const(name));
  return join3(lit(loom::buffer::constant("<tool_call>\n<function=")),
               as_const(name), lit(loom::buffer::constant(">\n")));
}

static Bytes canonical_tagged_parameter(Bytes prior, Bytes key, Bytes value) {
  check_tagged_name(as_const(key));
  check_no_collision(as_const(value),
                     lit(loom::buffer::constant("</parameter>")));
  Bytes result = join3(as_const(prior),
                       lit(loom::buffer::constant("<parameter=")),
                       as_const(key));
  result = join2(as_const(result), lit(loom::buffer::constant(">\n")));
  result = join2(as_const(result), as_const(value));
  return join2(as_const(result),
               lit(loom::buffer::constant("\n</parameter>\n")));
}

static Bytes canonical_tagged_end(Bytes prior) {
  return join2(as_const(prior),
               lit(loom::buffer::constant("</function>\n</tool_call>")));
}

Bytes parse_tools(Bytes schemas, Bytes response, long long truncated) {
  (void)truncated;
  ConstBytes text = as_const(response);
  long long size = byte_length(text);
  long long position = 0;
  Bytes xml = empty_bytes();
  bool active = true;
  while (active) {
    position = skip_output_space(text, position);
    if (position >= size) {
      active = false;
    } else {
      position = expect_marker(text, position, size,
                               lit(loom::buffer::constant("<tool_call>")));
      position = skip_output_space(text, position);
      position = expect_marker(text, position, size,
                               lit(loom::buffer::constant("<function=")));
      long long name_start = position;
      long long name_end = find_marker(
          text, name_start, lit(loom::buffer::constant(">")));
      Bytes name = copy_range(text, name_start, name_end - name_start);
      position = expect_marker(text, name_end, size,
                               lit(loom::buffer::constant(">")));
      Bytes function_xml = canonical_tagged_begin(name);
      bool arguments_active = true;
      while (arguments_active) {
        long long next = skip_output_space(text, position);
        if (!marker_at(text, next, lit(loom::buffer::constant("<parameter=")))) {
          arguments_active = false;
        } else {
          position = expect_marker(
              text, next, size, lit(loom::buffer::constant("<parameter=")));
          long long key_end =
              find_marker(text, position, lit(loom::buffer::constant(">")));
          Bytes key = copy_range(text, position, key_end - position);
          position = expect_marker(text, key_end, size,
                                   lit(loom::buffer::constant(">")));
          long long value_end = find_marker(
              text, position, lit(loom::buffer::constant("</parameter>")));
          Bytes value = copy_range(text, position, value_end - position);
          position = expect_marker(
              text, value_end, size, lit(loom::buffer::constant("</parameter>")));
          value = unframe_newline(value);
          function_xml = canonical_tagged_parameter(function_xml, key, value);
        }
      }
      position = skip_output_space(text, position);
      position = expect_marker(text, position, size,
                               lit(loom::buffer::constant("</function>")));
      position = skip_output_space(text, position);
      position = expect_marker(text, position, size,
                               lit(loom::buffer::constant("</tool_call>")));
      Bytes completed = canonical_tagged_end(function_xml);
      xml = join2(as_const(xml), as_const(completed));
    }
  }
  return parse_xml(as_const(schemas), as_const(xml), 0);
}

RenderToolResult render_tool(Bytes name, Bytes arguments, long long ordinal) {
  (void)ordinal;
  ParsedJson arguments_table = members(as_const(arguments));
  check_valid(arguments_table.type == kJsonObjectType,
              loom::buffer::constant("invalid source-derived turn completion"));
  ParsedJson copy = arguments_table;
  ConstBytes arguments_raw = as_const(arguments);
  Bytes result = join3(lit(loom::buffer::constant("\n<tool_call>\n<function=")),
                       as_const(name), lit(loom::buffer::constant(">\n")));
  long long count = arguments_table.count;
  for (long long i = 0; i < count; i = i + 1) {
    Bytes key = member_key(arguments_raw, copy, i);
    JsonValue item = member_at(arguments_raw, copy, i);
    Bytes value = item.kind == kJsonString ? item.raw : value_tojson(item);
    result = join2(as_const(result), lit(loom::buffer::constant("<parameter=")));
    result = join2(as_const(result), as_const(key));
    result = join2(as_const(result), lit(loom::buffer::constant(">\n")));
    result = join2(as_const(result), as_const(value));
    result = join2(as_const(result),
                   lit(loom::buffer::constant("\n</parameter>\n")));
  }
  result =
      join2(as_const(result),
            lit(loom::buffer::constant("</function>\n</tool_call>")));
  long long length = byte_length(as_const(result));
  return {result, length};
}

static void check_turn(bool condition) {
  check_valid(condition,
              loom::buffer::constant("invalid source-derived turn completion"));
}

static Bytes turn_prefix(ConstBytes prompt, ConstBytes tail) {
  long long length = byte_length(prompt);
  long long tail_length = byte_length(tail);
  bool fits = tail_length <= length;
  check_turn(fits);
  long long end = length - tail_length;
  bool exact = true;
  if (tail_length != 0) {
    Offset prompt_origin = offset_from(end);
    Offset tail_origin{0};
    Offset size = offset_from(tail_length);
    exact = loom::buffer::compare::bytes(prompt, prompt_origin, tail,
                                         tail_origin, size) == 0;
  }
  check_turn(exact);
  return copy_range(prompt, 0, end);
}

static Bytes render_completed_turn(ConstBytes content, ConstBytes tools) {
  if (byte_length(tools) != 0) {
    Bytes result =
        copy_bytes(lit(loom::buffer::constant("<|im_start|>assistant")));
    if (byte_length(content) != 0) {
      Bytes trimmed = trim_text(content);
      if (byte_length(as_const(trimmed)) != 0) {
        result = join2(as_const(result), lit(loom::buffer::constant("\n")));
        result = join2(as_const(result), as_const(trimmed));
        result = join2(as_const(result), lit(loom::buffer::constant("\n")));
      }
    }
    result = join2(as_const(result), tools);
    return join2(as_const(result), lit(loom::buffer::constant("<|im_end|>\n")));
  }
  Bytes result =
      copy_bytes(lit(loom::buffer::constant("<|im_start|>assistant\n")));
  result = join2(as_const(result), content);
  return join2(as_const(result), lit(loom::buffer::constant("<|im_end|>\n")));
}

CompleteTextResult complete_text(Bytes prompt, Bytes response, Bytes content,
                                 Bytes reasoning, Bytes tools,
                                 long long initial_state,
                                 long long final_state) {
  (void)final_state;
  long long format = static_cast<long long>(
      static_cast<unsigned long long>(initial_state) >> 32);
  check_turn(format == 0 || format == 1);
  bool append_invalid = (initial_state & 16) != 0;
  check_turn(!append_invalid);
  ConstBytes tail = format == 1
                        ? lit(loom::buffer::constant("<|im_start|>assistant\n"))
                        : lit(loom::buffer::constant(""));
  Bytes prefix = turn_prefix(as_const(prompt), tail);
  Bytes turn = render_completed_turn(as_const(content), as_const(tools));
  Bytes canonical = join2(as_const(prefix), as_const(turn));
  Bytes expected = join3(as_const(prompt), as_const(response),
                         lit(loom::buffer::constant("<|im_end|>")));
  bool exact = bytes_equal(as_const(canonical), as_const(expected));
  bool visible = bytes_equal(as_const(response), as_const(content));
  bool no_reasoning = byte_length(as_const(reasoning)) == 0;
  bool no_tools = byte_length(as_const(tools)) == 0;
  bool stable = (initial_state & 8) == 0;
  bool reusable = exact && visible && no_reasoning && no_tools && stable;
  return {canonical, reusable ? 1 : 0};
}

PrepareInputResult prepare_input(Bytes text, Bytes media,
                                 long long media_count, int format,
                                 int boundary, long long capacity) {
  (void)media;
  bool valid_text_only = media_count == 0;
  bool valid_format = static_cast<unsigned>(format) <= 1U;
  bool valid_boundary = static_cast<unsigned>(boundary) <= 2U;
  bool valid_capacity =
      static_cast<unsigned long long>(capacity) <= 2305843009213693950ULL;
  bool valid =
      valid_text_only && valid_format && valid_boundary && valid_capacity;
  check_valid(valid, loom::buffer::constant(
                         "unsupported source input format, boundary, media or "
                         "capacity"));
  ConstBytes empty_key = lit(loom::buffer::constant(""));
  ConstBytes user_prefix = lit(loom::buffer::constant("<|im_start|>user\n"));
  ConstBytes user_suffix =
      lit(loom::buffer::constant("<|im_end|>\n<|im_start|>assistant\n"));
  ConstBytes separator = empty_key;
  if (boundary == 1) {
    separator = lit(loom::buffer::constant("<|im_end|>\n"));
  } else if (boundary == 2) {
    separator = lit(loom::buffer::constant("\n"));
  }
  Bytes rendered = empty_bytes();
  if (format == 1) {
    Bytes fragment = empty_bytes();
    if (boundary == 0) {
      fragment = join3(user_prefix, as_const(text), user_suffix);
    } else {
      fragment = join4(separator, user_prefix, as_const(text), user_suffix);
    }
    rendered = fragment;
  } else if (boundary == 0) {
    rendered = copy_bytes(as_const(text));
  } else {
    rendered = join2(separator, as_const(text));
  }
  long long probe = capacity + 1;
  EncodeResult encoded = encode(as_const(rendered), 0, probe);
  bool fits = encoded.count <= capacity;
  check_valid(fits, loom::buffer::constant("complete input exceeds token capacity"));
  long long count = encoded.count;
  long long count_limit = 2147483647LL;
  check_valid(count <= count_limit,
              loom::buffer::constant(
                  "encoded input exceeds the numerical token domain"));
  loom::assume(loom::predicate::range(count, 0, 2147483647LL));
  const long long vocabulary = 151936LL;
  Bytes tokens = encoded.tokens;
  auto tokens_i32 = loom::buffer::cast<int>(tokens);
  auto token_view = loom::buffer::view<loom::type::dynamic>(
      tokens_i32, Offset{0}, loom::type::indices{loom::index::cast(count)});
  Index token_bound = loom::view::dim<0>(token_view);
  for (long long i = 0; i < count; i = i + 1) {
    loom::assume(loom::predicate::range(i, 0, 2147483647LL));
    Index token_index = loom::index::cast(i);
    loom::assume(loom::predicate::lt(token_index, token_bound));
    int token = loom::view::load(token_view, token_index);
    unsigned long long widened =
        static_cast<unsigned long long>(static_cast<unsigned int>(token));
    bool inside = widened < static_cast<unsigned long long>(vocabulary);
    check_valid(inside, loom::buffer::constant(
                            "encoded input exceeds the numerical token domain"));
  }
  return {tokens, count, empty_bytes()};
}
