// Copyright (c) 2025-2026 Brevis.
// SPDX-License-Identifier: MIT OR Apache-2.0

#pragma once

#include "tracegen/common/prelude.cuh"
#include <cstdint>

namespace pico_gpu::keccak {

  constexpr static const uintptr_t STATE_SIZE = 25;
  // U64 upgrade: each u64 state word is one memory record (was STATE_SIZE * 2 for u32).
  constexpr static const uintptr_t STATE_NUM_WORDS = STATE_SIZE;
  /// One row per permutation event. Mirrors Rust `KeccakControlCols` (`keccak256/control.rs`) up to
  /// its last 8 columns, the code range, which `code_range::fill` writes after this chip's
  /// kernel; the kernel strides rows by the Rust width it is passed. Uses the `pico_gpu::` gadgets,
  /// which carry `populate()`.
  template <typename T>
  struct KeccakControlCols {
    T chunk;
    T clk;
    pico_gpu::SyscallAddrGadget<T> state_addr;
    pico_gpu::AddrAddGadget<T> state_addrs[STATE_NUM_WORDS];
    MemoryReadCols<T> state_read[STATE_NUM_WORDS];
    MemoryWriteCols<T> state_write[STATE_NUM_WORDS];
    T is_real;
  };

  constexpr static const uintptr_t NUM_KECCAK_CONTROL_COLS = 534;
  static_assert(sizeof(KeccakControlCols<uint32_t>) == NUM_KECCAK_CONTROL_COLS * sizeof(uint32_t),
    "KeccakControlCols layout drifted from the Rust side (534 columns before the code range)");

  /// Keccak permutation event data (u64 upgrade).
  /// Matches Rust FFIKeccakPermuteEvent layout.
  struct KeccakPermuteEvent {
    uint32_t chunk;
    uint32_t clk;
    uint64_t pre_state[STATE_SIZE];
    uint64_t post_state[STATE_SIZE];

    /// U64 MemoryReadRecord: { value: u64, chunk: u32, timestamp: u32, prev_chunk: u32, prev_timestamp: u32 }.
    MemoryReadRecordU64 state_read_records[STATE_NUM_WORDS];
    /// U64 MemoryWriteRecord: { value: u64, chunk: u32, timestamp: u32, prev_value: u64, prev_chunk: u32, prev_timestamp: u32 }.
    MemoryWriteRecordU64 state_write_records[STATE_NUM_WORDS];
    uint32_t state_addr;
  };

} // namespace pico_gpu::keccak