// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Qwen3-Coder text-v2 chat exports backed by the direct C++ Qwen3-Coder
// template renderer and XML tool parser.

#include "../service.h"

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
RenderToolResult render_tool(Bytes name, Bytes raw_arguments,
                             long long ordinal);
ReasoningResult chat_reasoning();
ImageLimitsResult chat_image_limits();

PrepareInputResult text_prepare_input_v2(Bytes text, Bytes markers,
                                         long long marker_count, int format,
                                         int boundary, long long capacity) {
  return prepare_input(text, markers, marker_count, format, boundary,
                       capacity);
}

ChatBeginResult text_chat_begin_v2(Bytes request, Bytes tools) {
  return chat_begin(request, tools);
}

ChatMessageResult text_chat_message_v2(
    Bytes raw, Bytes role, Bytes content, Bytes parts, Bytes frames,
    Bytes reasoning, Bytes calls, long long state, long long ordinal,
    long long fields, long long part_count) {
  return chat_message(raw, role, content, parts, frames, reasoning, calls,
                      state, ordinal, fields, part_count);
}

ChatEndResult text_chat_end_v2(long long state) {
  return chat_end(state);
}

OutputNextResult text_output_next_v2(Bytes response, long long previous,
                                     long long state, int phase) {
  return output_next(response, previous, state, phase);
}

Bytes text_parse_tools_v2(Bytes schemas, Bytes response,
                          long long truncated) {
  return parse_tools(schemas, response, truncated);
}

CompleteTextResult text_complete_text_v2(
    Bytes prompt, Bytes response, Bytes content, Bytes reasoning, Bytes tools,
    long long initial_state, long long final_state) {
  return complete_text(prompt, response, content, reasoning, tools,
                       initial_state, final_state);
}

RenderToolResult text_render_tool_v2(Bytes name, Bytes raw_arguments,
                                     long long ordinal) {
  return render_tool(name, raw_arguments, ordinal);
}

ReasoningResult text_chat_reasoning_v2() { return chat_reasoning(); }

ImageLimitsResult text_chat_image_limits_v2() { return chat_image_limits(); }
