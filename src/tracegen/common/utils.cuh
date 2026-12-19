// Copyright (c) 2025-2026 Brevis.
// SPDX-License-Identifier: MIT OR Apache-2.0

#pragma once

#include <cmath>
#include <cstddef>
#include <tuple>
#include "common/rusterror.h"
#include "tracegen/common/prelude.cuh"

namespace pico_gpu {
  // Compiles to a no-op with -O3 and the like.
  __PICO_HOSTDEV__ inline array_t<uint8_t, 4> u32_to_le_bytes(uint32_t n)
  {
    return {
      (uint8_t)(n >> 8 * 0),
      (uint8_t)(n >> 8 * 1),
      (uint8_t)(n >> 8 * 2),
      (uint8_t)(n >> 8 * 3),
    };
  }

  __PICO_HOSTDEV__ inline array_t<uint8_t, 8> u64_to_le_bytes(uint64_t n)
  {
    return {
      (uint8_t)(n >> 8 * 0), (uint8_t)(n >> 8 * 1), (uint8_t)(n >> 8 * 2), (uint8_t)(n >> 8 * 3),
      (uint8_t)(n >> 8 * 4), (uint8_t)(n >> 8 * 5), (uint8_t)(n >> 8 * 6), (uint8_t)(n >> 8 * 7),
    };
  }

  template <class F>
  __PICO_HOSTDEV__ inline void write_word_from_u32_v2(Word<F>& word, const uint32_t value)
  {
    word._0[0] = F::from_canonical_u8(value);
    word._0[1] = F::from_canonical_u8(value >> 8);
    word._0[2] = F::from_canonical_u8(value >> 16);
    word._0[3] = F::from_canonical_u8(value >> 24);
  }

  __PICO_HOSTDEV__ inline void build_global_message_u64(
    uint32_t* message, uint32_t chunk, uint32_t clk, uint64_t addr, uint64_t value)
  {
    const uint32_t a0 = static_cast<uint32_t>(addr & 0xFFFF);
    const uint32_t a1 = static_cast<uint32_t>((addr >> 16) & 0xFFFF);
    const uint32_t a2 = static_cast<uint32_t>((addr >> 32) & 0xFFFF);
    const uint32_t v0 = static_cast<uint32_t>(value & 0xFFFF);
    const uint32_t v1 = static_cast<uint32_t>((value >> 16) & 0xFFFF);
    const uint32_t v2_lower = static_cast<uint32_t>((value >> 32) & 0xFF);
    const uint32_t v2_upper = static_cast<uint32_t>((value >> 40) & 0xFF);
    const uint32_t v3 = static_cast<uint32_t>((value >> 48) & 0xFFFF);

    message[0] = chunk;
    message[1] = clk;
    message[2] = a0;
    message[3] = a1;
    message[4] = a2;
    message[5] = v0 + (v2_lower << 16);
    message[6] = v1 + (v2_upper << 16);
    message[7] = v3;
  }
} // namespace pico_gpu
