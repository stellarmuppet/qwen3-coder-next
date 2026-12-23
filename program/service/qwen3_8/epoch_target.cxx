// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Target computation sits after proposal and before feedback/predictor catch-up.
// The returned frontier covers target outputs and accepted-state publication.
// The source composition supplies exactly one provider of this family.

#include "../service.h"

LOOM_TEMPLATE_DEF(epoch_feedback_bank)
[[loom::priority(-1)]]
bool requested_feedback_bank(Bytes state, int requested) {
  return requested != 0;
}
