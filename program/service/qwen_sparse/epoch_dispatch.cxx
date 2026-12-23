// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Target-only epoch dispatch for packed text-v2 execution.

#include "../service.h"

[[loom::import("runner")]] long long execute_6(
    int stage, HalBufferPtr b0, HalBufferPtr b1, HalBufferPtr b2,
    HalBufferPtr b3, HalBufferPtr b4, HalBufferPtr b5);

LOOM_TEMPLATE_DEF(epoch_target)
long long qwen_coder_epoch_dispatch(
    Bytes control_state, bool verify, bool mixed, int target_stage,
    int verify_stage, HalBufferPtr residual, HalBufferPtr metadata,
    HalBufferPtr origins, HalBufferPtr state, HalBufferPtr tokens,
    HalBufferPtr outputs, HalBufferPtr committed, HalBufferPtr results) {
  (void)control_state;
  (void)verify;
  (void)mixed;
  (void)verify_stage;
  (void)committed;
  (void)results;
  long long completion =
      execute_6(target_stage, residual, metadata, origins, state, tokens,
                outputs);
  return completion;
}
