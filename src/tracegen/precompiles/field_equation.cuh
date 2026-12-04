// Copyright (c) 2025-2026 Brevis.
// SPDX-License-Identifier: MIT OR Apache-2.0

#pragma once

#include "tracegen/common/types.cuh"
#include "tracegen/riscv/byte.cuh"
#include "tracegen/precompiles/fp_op.cuh"

/// The columns of one field equation, as `FieldOpCols::populate_equation` fills them in Pico
/// (`vm/src/chips/gadgets/field/field_op.rs`): `lhs`, a polynomial in byte limbs read at `2^8`, is
/// `carry * p`. The result's limbs are bytes, the carry's bytes but its top limb a u16, and the
/// witness `w`, with `lhs - carry * p = w * (x - 2^8)`, is stored plus `2^15`.
///
/// A caller builds `lhs` with `clear`, `add_product`, `add_element` and `add_constant`, from the
/// same terms Pico's AIR evaluates, then calls `populate`.
namespace pico_gpu::field_equation {

  static constexpr int64_t EquationWitnessOffset = 1 << 15;

  /// Zeroes `lhs`, `2 * NumLimbs - 1` coefficients.
  template <const int NumLimbs>
  __PICO_HOSTDEV__ inline void clear(int64_t* lhs)
  {
    for (int i = 0; i < 2 * NumLimbs - 1; ++i)
      lhs[i] = 0;
  }

  /// `lhs += k * a * b`.
  template <const int NumLimbs>
  __PICO_HOSTDEV__ inline void
  add_product(int64_t* lhs, const int64_t k, const uint8_t a[NumLimbs], const uint8_t b[NumLimbs])
  {
    for (int i = 0; i < NumLimbs; ++i) {
      if (a[i] == 0) continue;
      const int64_t ka = k * static_cast<int64_t>(a[i]);
      for (int j = 0; j < NumLimbs; ++j)
        lhs[i + j] += ka * static_cast<int64_t>(b[j]);
    }
  }

  /// `lhs += k * a`.
  template <const int NumLimbs>
  __PICO_HOSTDEV__ inline void add_element(int64_t* lhs, const int64_t k, const uint8_t a[NumLimbs])
  {
    for (int i = 0; i < NumLimbs; ++i)
      lhs[i] += k * static_cast<int64_t>(a[i]);
  }

  /// `lhs += k`, a constant.
  __PICO_HOSTDEV__ inline void add_constant(int64_t* lhs, const int64_t k) { lhs[0] += k; }

  /// `p^-1 mod 2^32` for an odd `p0`, by Newton's iteration: each step doubles the bits that are
  /// right, from the 3 of `p0` itself.
  __PICO_HOSTDEV__ inline uint32_t inverse_mod_2_32(const uint32_t p0)
  {
    uint32_t x = p0;
    for (int i = 0; i < 4; ++i)
      x *= 2u - p0 * x;
    return x;
  }

  /// Fills `cols` for `lhs = carry * p`: `result` is the value its own limbs hold. `lhs` is
  /// overwritten with the vanishing polynomial. `quotient` has `NumWitnesses` coefficients of room.
  ///
  /// `lhs` can reach about `2 p^2`, past `2 * NumWords` words, but it is a multiple of the odd
  /// modulus and its carry fits `NumWords + 1` words, so the carry is the exact quotient modulo
  /// `2^{32 (NumWords + 1)}`: the low words of `lhs` divided one word at a time, each digit the
  /// word times `p^-1 mod 2^32`.
  template <class F, const int NumWords, const int NumLimbs, const int NumWitnesses>
  __PICO_HOSTDEV__ inline void populate(
    FieldOpCols<F, NumLimbs, NumWitnesses>& cols,
    const uint32_t result[NumWords],
    int64_t* lhs,
    const uint32_t modulus[NumWords],
    int64_t* quotient,
    F* byte_trace)
  {
    static_assert(NumLimbs == 4 * NumWords, "a word is four byte limbs");
    static_assert(NumWitnesses == 2 * NumLimbs - 2, "the witness is one shorter than the products");
    constexpr int CarryWords = NumWords + 1;
    constexpr int CarryBytes = 4 * CarryWords;

    // The result.
    fp_op::words_to_t_bytes_le<F, NumWords, NumLimbs>(result, cols.result, byte_trace);

    // The low bytes of lhs, in two's complement: each coefficient plus what the lower ones carry.
    uint32_t low[CarryWords];
    {
      int64_t acc = 0;
      for (int w = 0; w < CarryWords; ++w) {
        uint32_t word = 0;
        for (int b = 0; b < 4; ++b) {
          const int i = 4 * w + b;
          acc += (i < 2 * NumLimbs - 1) ? lhs[i] : 0;
          word |= static_cast<uint32_t>(acc & 0xff) << (8 * b);
          acc >>= 8; // arithmetic: the floor, with the byte the remainder
        }
        low[w] = word;
      }
    }

    // The carry, word by word.
    uint32_t carry[CarryWords];
    {
      const uint32_t p_inv = inverse_mod_2_32(modulus[0]);
      for (int i = 0; i < CarryWords; ++i) {
        const uint32_t q = low[i] * p_inv;
        carry[i] = q;
        uint64_t borrow = 0;
        for (int j = 0; i + j < CarryWords; ++j) {
          const uint64_t sub = static_cast<uint64_t>(q) * (j < NumWords ? modulus[j] : 0u) + borrow;
          const uint32_t sub_lo = static_cast<uint32_t>(sub);
          borrow = (sub >> 32) + (low[i + j] < sub_lo ? 1 : 0);
          low[i + j] -= sub_lo;
        }
      }
    }
    uint8_t carry_bytes[CarryBytes];
    for (int w = 0; w < CarryWords; ++w) {
      for (int b = 0; b < 4; ++b)
        carry_bytes[4 * w + b] = static_cast<uint8_t>(carry[w] >> (8 * b));
    }
    // Limbs: bytes, the top one a u16 of the next two.
    const uint16_t carry_top =
      static_cast<uint16_t>(carry_bytes[NumLimbs - 1]) | (static_cast<uint16_t>(carry_bytes[NumLimbs]) << 8);
    for (int i = 0; i < NumLimbs - 1; ++i)
      cols.carry[i] = F::from_canonical_u8(carry_bytes[i]);
    cols.carry[NumLimbs - 1] = F::from_canonical_u16(carry_top);
    if (byte_trace) {
      byte::add_u8_range_checks<F>(byte_trace, carry_bytes, NumLimbs - 1);
      byte::add_u16_range_check<F>(byte_trace, carry_top);
    }

    // The vanishing polynomial, lhs - carry * p, and its quotient by (x - 2^8).
    uint8_t m[NumLimbs];
    fp_op::words_to_bytes_le<NumWords, NumLimbs>(modulus, m);
    for (int i = 0; i < NumLimbs; ++i) {
      const int64_t c = (i == NumLimbs - 1) ? static_cast<int64_t>(carry_top) : static_cast<int64_t>(carry_bytes[i]);
      if (c == 0) continue;
      for (int j = 0; j < NumLimbs; ++j)
        lhs[i + j] -= c * static_cast<int64_t>(m[j]);
    }
    fp_op::synthetic_division_mul<NumLimbs, 8, NumWitnesses, 2 * NumLimbs - 1>(lhs, quotient);

    for (int i = 0; i < NumWitnesses; ++i) {
      const uint16_t w = static_cast<uint16_t>(quotient[i] + EquationWitnessOffset);
      cols.witness[i] = F::from_canonical_u16(w);
      if (byte_trace) byte::add_u16_range_check<F>(byte_trace, w);
    }
  }

  /// `(a + b) mod p` for `a, b < p`.
  template <const int NumWords>
  __PICO_HOSTDEV__ inline void
  mod_add(const uint32_t a[NumWords], const uint32_t b[NumWords], const uint32_t p[NumWords], uint32_t out[NumWords])
  {
    uint64_t c = 0;
    for (int i = 0; i < NumWords; ++i) {
      c += static_cast<uint64_t>(a[i]) + b[i];
      out[i] = static_cast<uint32_t>(c);
      c >>= 32;
    }
    if (c != 0 || fp_op::are_words_greater_equal<NumWords>(out, p)) {
      fp_op::sub_words_with_borrow_norestrict<NumWords>(out, p, out);
    }
  }

  /// `(a - b) mod p` for `a, b < p`.
  template <const int NumWords>
  __PICO_HOSTDEV__ inline void
  mod_sub(const uint32_t a[NumWords], const uint32_t b[NumWords], const uint32_t p[NumWords], uint32_t out[NumWords])
  { fp_op::mod_sub_words<NumWords>(a, b, out, p, false); }

  /// `a^-1 mod p` for a prime `p`, `mod_minus_two` = `p - 2`; on the device in Montgomery form.
  template <const int NumWords, const int NumLimbs>
  __PICO_HOSTDEV__ inline void mod_inverse(
    const uint32_t a[NumWords],
    const uint32_t p[NumWords],
    const uint32_t mod_minus_two[NumWords],
    const uint32_t rr[NumWords],
    const uint32_t m0,
    uint32_t out[NumWords])
  {
#ifdef __CUDA_ARCH__
    fast_mont::mont_modpow<NumWords>(a, mod_minus_two, p, rr, m0, out);
#else
    (void)rr;
    (void)m0;
    fp_op::modpow_words<NumWords, NumLimbs>(a, mod_minus_two, p, out);
#endif
  }
} // namespace pico_gpu::field_equation
