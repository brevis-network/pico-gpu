// Copyright (c) 2025-2026 Brevis.
// SPDX-License-Identifier: MIT OR Apache-2.0

#pragma once

// KoalaBear width-16 Poseidon2 parameters shared by the prover hash and recursion trace.
// The prover embeds the round constants. Recursion receives them in a device buffer.
namespace poseidon2 {
  constexpr int state_width = 16;
  constexpr int half_external_rounds = 4;
  constexpr int internal_rounds = 20;
  constexpr int alpha = 3;
  constexpr int EXTERNAL_ROUNDS = 8;
} // namespace poseidon2
