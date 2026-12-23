// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Model identity exposed to the text service.

#include <loomcxx/buffer.h>

extern const char qwen_coder_model_name[25] = {
    'Q', 'w', 'e', 'n', '/', 'Q', 'w', 'e', 'n', '3', '-', 'C', 'o',
    'd', 'e', 'r', '-', 'N', 'e', 'x', 't', '-', 'F', 'P', '8'};

loom::type::buffer<const char> text_model_name_v2() {
  return loom::buffer::root(qwen_coder_model_name);
}
