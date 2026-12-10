// Copyright (c) 2025-2026 Brevis.
// SPDX-License-Identifier: MIT OR Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include "common/rusterror.h"
#include "tracegen/common/code_range.cuh"
#include "tracegen/common/prelude.cuh"
#include "tracegen/common/types.cuh"
#include "tracegen/common/utils.cuh"
#include "tracegen/riscv/byte.cuh"
#include "tracegen/riscv/memory_read_write.cuh"

// ─── MemoryCopy ─────────────────────────────────────────────────────
//
// The device half of Rust `chips/chips/riscv_memory/copy/traces.rs`: the rows of a chunk's MEMCPY /
// MEMSET calls, and their byte lookups into the device byte table. `populate_row` mirrors
// `MemoryCopyChip::event_to_rows` value for value, so the device trace equals the host's.
//
// A call takes a control row and one data row per destination dword. The host stages each call
// once (`MemoryCopyCall`) and each row's memory records once (`MemoryCopyRow`), the rows of all
// calls back to back in trace order; a thread fills one row, finding its call by the calls' first
// rows. The two values the host carries from row to row are a row's own: the previous row's source
// dword is that row's read, and the bytes still to write follow from the row's dword.
namespace pico_gpu::memory_copy {
  using namespace pico_gpu;
  using namespace pico_gpu::byte;

  constexpr size_t DWORD_BYTES = 8;
  /// `MEMORY_COPY_LEN_BITS`: `len - 1` is range-checked to this many bits.
  constexpr uint8_t LEN_BITS = 11;
  /// Register a2, which the control row reads the length from.
  constexpr uint32_t X12 = 12;

  template <class T>
  struct U16ToU8 {
    T low_bytes[WORD_SIZE];
  };

  // Field-for-field mirror of the Rust `MemoryCopyCols`.
  template <class T>
  struct MemoryCopyCols {
    T is_ctrl;
    T is_data;
    T is_first;
    T is_last;

    T chunk;
    T clk;
    T is_copy;
    T shift[DWORD_BYTES];
    T fill;

    T ctrl_copy;
    T dst[2];
    T arg2[3];
    T fill_hi;
    T dst_inv;
    T src_inv;
    T src_borrow;
    CodeRangeCols<T> code_range;

    MemoryReadWriteLiteCols<T> access;
    T addr[2];
    T addr_carry;
    T addr_carry_inv;
    T reads;
    MemoryReadLiteCols<T> src;
    T src_addr[2];
    T src_carry;
    T src_carry_inv;
    U16ToU8<T> src_bytes;
    T lo[4];
    U16ToU8<T> lo_bytes;

    T start[DWORD_BYTES];

    T remaining;
    T end[DWORD_BYTES];
    T mask[DWORD_BYTES];
    U16ToU8<T> old_bytes;
  };

  // Rust `FfiMemoryCopyCall`: one call, and where its rows start in the trace.
  struct MemoryCopyCall {
    uint64_t dst;
    uint64_t arg2;
    MemoryReadRecordU64 len_record;
    uint32_t chunk;
    uint32_t clk;
    uint32_t row_start;
    uint32_t is_copy;
  };

  // Rust `FfiMemoryCopyRow`: a row's source read, when it has one, and a data row's write.
  struct MemoryCopyRow {
    MemoryReadRecordU64 read;
    MemoryWriteRecordU64 write;
    uint32_t has_read;
    uint32_t _pad;
  };

  static_assert(sizeof(MemoryCopyCall) == 56, "MemoryCopyCall must match Rust FfiMemoryCopyCall");
  static_assert(sizeof(MemoryCopyRow) == 64, "MemoryCopyRow must match Rust FfiMemoryCopyRow");

  template <class F>
  __device__ inline void write_limbs(F* out, uint64_t addr)
  {
    out[0] = F::from_canonical_u16(static_cast<uint16_t>(addr));
    out[1] = F::from_canonical_u16(static_cast<uint16_t>(addr >> 16));
  }

  template <class F>
  __device__ inline F inverse_or_zero(F x)
  {
    return x == F::zero() ? F::zero() : x.reciprocal();
  }

  // The carry flag and its pin for `low + 8`, `low` a dword's low limb.
  template <class F>
  __device__ inline void write_carry(F& carry, F& carry_inv, uint16_t low)
  {
    if (low == 0xfff8) {
      carry = F::one();
      carry_inv = F::zero();
    } else {
      carry = F::zero();
      carry_inv = (F::from_canonical_u16(low) - F::from_canonical_u16(0xfff8)).reciprocal();
    }
  }

  template <class F>
  __device__ inline void populate_u16_to_u8_unsafe(U16ToU8<F>& g, uint64_t value)
  {
    for (int i = 0; i < WORD_SIZE; ++i) {
      g.low_bytes[i] = F::from_canonical_u8(static_cast<uint8_t>(value >> (16 * i)));
    }
  }

  template <class F>
  __device__ inline void populate_u16_to_u8_safe(U16ToU8<F>& g, F* byte_trace, uint64_t value)
  {
    for (int i = 0; i < WORD_SIZE; ++i) {
      const uint16_t limb = static_cast<uint16_t>(value >> (16 * i));
      const uint8_t low = static_cast<uint8_t>(limb);
      g.low_bytes[i] = F::from_canonical_u8(low);
      add_u8_range_check<F>(byte_trace, low, static_cast<uint8_t>(limb >> 8));
    }
  }

  // The bits of `dword`'s bytes that lie in `[dst, dst + len)`.
  __device__ inline uint8_t byte_mask(uint64_t dst, uint64_t len, uint64_t dword)
  {
    const uint64_t lo = (dst > dword ? dst : dword) - dword;
    const uint64_t end = dst + len < dword + 8 ? dst + len : dword + 8;
    const uint64_t hi = end - dword;
    return static_cast<uint8_t>(((1u << hi) - (1u << lo)) & 0xff);
  }

  // Row `r` of `call` (0 its control row), `row` its records and `prev` the previous row's.
  template <class F>
  __device__ void populate_row(
    MemoryCopyCols<F>& cols,
    const MemoryCopyCall& call,
    const uint32_t r,
    const MemoryCopyRow& row,
    const MemoryCopyRow* prev,
    const uint64_t code_start,
    const uint64_t code_end,
    F* byte_trace)
  {
    const bool is_copy = call.is_copy != 0;
    const uint64_t len = call.len_record.value;
    const uint64_t dst = call.dst;
    // CopyGeometry::new.
    const uint64_t dst_offset = dst & 7;
    const uint64_t dst_dword = dst - dst_offset;
    const uint64_t dst_dwords = ((dst + len + 7) >> 3) - (dst >> 3);
    const uint64_t aligned = call.arg2 - dst_offset;
    const uint64_t shift = aligned & 7;
    const uint64_t src_dword = aligned - shift;
    const uint8_t fill = is_copy ? 0 : static_cast<uint8_t>(call.arg2);

    cols.chunk = F::from_canonical_u32(call.chunk);
    cols.clk = F::from_canonical_u32(call.clk);
    cols.is_copy = F::from_bool(is_copy);
    if (is_copy) cols.shift[shift] = F::one();
    cols.fill = F::from_canonical_u8(fill);

    const uint64_t src_addr = is_copy ? src_dword + 8 * static_cast<uint64_t>(r) : 8 * static_cast<uint64_t>(r);
    write_limbs(cols.src_addr, src_addr);
    if (is_copy) write_carry(cols.src_carry, cols.src_carry_inv, static_cast<uint16_t>(src_addr));
    const bool reads = is_copy && row.has_read != 0;
    cols.reads = F::from_bool(reads);
    if (reads) {
      const MemoryReadRecordU64& rd = row.read;
      memory_read_write_u64::populate_access_lite_u64(
        cols.src.access, rd.chunk, rd.timestamp, rd.value, rd.prev_chunk, rd.prev_timestamp, rd.value,
        byte_trace);
      populate_u16_to_u8_safe(cols.src_bytes, byte_trace, rd.value);
    }
    if (r > 0) {
      const uint64_t prev_src = (is_copy && prev->has_read != 0) ? prev->read.value : 0;
      for (int i = 0; i < 4; ++i) {
        cols.lo[i] = F::from_canonical_u16(static_cast<uint16_t>(prev_src >> (16 * i)));
      }
      populate_u16_to_u8_unsafe(cols.lo_bytes, prev_src);
    }

    if (r == 0) {
      // The control row.
      cols.is_ctrl = F::one();
      cols.ctrl_copy = F::from_bool(is_copy);
      write_limbs(cols.dst, dst);
      const uint16_t dst_hi = static_cast<uint16_t>(dst >> 16);
      cols.dst_inv = inverse_or_zero(F::from_canonical_u16(dst_hi));
      add_u16_range_check<F>(byte_trace, static_cast<uint16_t>(dst_hi + 1));
      if (is_copy) {
        write_limbs(cols.arg2, call.arg2);
        cols.arg2[2] = F::zero();
        const uint16_t src_hi = static_cast<uint16_t>(call.arg2 >> 16);
        cols.src_inv = inverse_or_zero(F::from_canonical_u16(src_hi));
        add_u16_range_check<F>(byte_trace, static_cast<uint16_t>(src_hi + 1));
        const int64_t low = static_cast<int64_t>(static_cast<uint16_t>(call.arg2)) -
                            static_cast<int64_t>(dst_offset) - static_cast<int64_t>(shift);
        cols.src_borrow = F::from_bool(low < 0);
        add_bit_range_check<F>(byte_trace, static_cast<uint16_t>(static_cast<uint16_t>(src_dword) / 8), 13);
      } else {
        const uint64_t a1 = call.arg2;
        cols.arg2[0] = F::from_canonical_u16(static_cast<uint16_t>(a1));
        cols.arg2[1] = F::from_canonical_u16(static_cast<uint16_t>(a1 >> 16));
        cols.arg2[2] = F::from_canonical_u16(static_cast<uint16_t>(a1 >> 32));
        const uint8_t fill_hi = static_cast<uint8_t>(a1 >> 8);
        cols.fill_hi = F::from_canonical_u8(fill_hi);
        add_u8_range_check<F>(byte_trace, fill, fill_hi);
      }
      // `populate_read` of the length record: prev_value is the value read.
      const MemoryReadRecordU64& lr = call.len_record;
      memory_read_write_u64::write_word_from_u64(cols.access.prev_value, lr.value);
      memory_read_write_u64::populate_access_lite_u64(
        cols.access.access, lr.chunk, lr.timestamp, lr.value, lr.prev_chunk, lr.prev_timestamp, lr.value,
        byte_trace);
      cols.addr[0] = F::from_canonical_u32(X12);
      cols.addr[1] = F::zero();
      add_bit_range_check<F>(byte_trace, static_cast<uint16_t>(len - 1), LEN_BITS);
      code_range::populate<F>(cols.code_range, dst, len, code_start, code_end, byte_trace);
      cols.start[dst_offset] = F::one();
      add_bit_range_check<F>(byte_trace, static_cast<uint16_t>(static_cast<uint16_t>(dst_dword) / 8), 13);
      populate_u16_to_u8_unsafe(cols.old_bytes, lr.value);
      return;
    }

    // A data row: destination dword `r - 1`.
    const uint64_t i = r - 1;
    cols.is_data = F::one();
    cols.is_first = F::from_bool(i == 0);
    cols.is_last = F::from_bool(i + 1 == dst_dwords);
    const uint64_t dword = dst_dword + 8 * i;
    write_limbs(cols.addr, dword);
    write_carry(cols.addr_carry, cols.addr_carry_inv, static_cast<uint16_t>(dword));
    const MemoryWriteRecordU64& w = row.write;
    memory_read_write_u64::write_word_from_u64(cols.access.prev_value, w.prev_value);
    memory_read_write_u64::populate_access_lite_u64(
      cols.access.access, w.chunk, w.timestamp, w.value, w.prev_chunk, w.prev_timestamp, w.prev_value,
      byte_trace);
    populate_u16_to_u8_safe(cols.old_bytes, byte_trace, w.prev_value);
    const uint32_t mask = byte_mask(dst, len, dword);
    const int first = __ffs(mask) - 1;
    const int last = 31 - __clz(mask);
    cols.start[first] = F::one();
    cols.end[last] = F::one();
    for (int j = 0; j < 8; ++j) {
      cols.mask[j] = F::from_bool((mask >> j) & 1);
    }
    // The bytes before this dword are all written by the rows before it.
    const uint64_t from = dword > dst ? dword : dst;
    cols.remaining = F::from_canonical_u32(static_cast<uint32_t>(dst + len - from));
  }

  template <class F>
  __global__ void memory_copy_rows_kernel(
    const size_t num_rows,
    const MemoryCopyCall* calls,
    const size_t num_calls,
    const MemoryCopyRow* rows,
    F* trace,
    const uint64_t code_start,
    const uint64_t code_end,
    F* byte_trace)
  {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_rows) return;
    // The last call whose rows start at or before this one.
    size_t lo = 0, hi = num_calls;
    while (hi - lo > 1) {
      const size_t mid = lo + (hi - lo) / 2;
      if (calls[mid].row_start <= idx) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const MemoryCopyCall& call = calls[lo];
    const uint32_t r = static_cast<uint32_t>(idx - call.row_start);
    MemoryCopyCols<F>& cols =
      *reinterpret_cast<MemoryCopyCols<F>*>(trace + idx * (sizeof(MemoryCopyCols<F>) / sizeof(F)));
    populate_row<F>(cols, call, r, rows[idx], r > 0 ? &rows[idx - 1] : nullptr, code_start, code_end, byte_trace);
  }

  // The trace of `num_calls` calls taking `num_rows` rows, zero past them to `trace_size`
  // elements; the byte lookups go to `byte_trace`. `num_cols` is the Rust width, checked against
  // this mirror.
  template <class F>
  inline RustError generate_main(
    const size_t num_cols,
    const size_t num_calls,
    const size_t num_rows,
    const size_t trace_size,
    const MemoryCopyCall* calls,
    const MemoryCopyRow* rows,
    const uint64_t code_start,
    const uint64_t code_end,
    F* trace,
    F* byte_trace,
    cudaStream_t stream)
  {
    if (num_cols != sizeof(MemoryCopyCols<F>) / sizeof(F)) {
      return RustError{cudaErrorInvalidValue};
    }
    if (num_rows * num_cols > trace_size) {
      return RustError{cudaErrorInvalidValue};
    }
    try {
      CUDA_OK(cudaMemsetAsync(trace, 0, trace_size * sizeof(F), stream));
      if (num_rows == 0) return RustError{cudaSuccess};
      const int block_size = 256;
      const int grid_size = static_cast<int>((num_rows + block_size - 1) / block_size);
      memory_copy_rows_kernel<F><<<grid_size, block_size, 0, stream>>>(
        num_rows, calls, num_calls, rows, trace, code_start, code_end, byte_trace);
      CUDA_OK(cudaGetLastError());
    } catch (const cuda_error& e) {
      return RustError{e.code()};
    }
    return RustError{cudaSuccess};
  }
} // namespace pico_gpu::memory_copy
