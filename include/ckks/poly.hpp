// Polynomials of Z_Q[X]/(X^N + 1) in RNS (residue number system) form.
#pragma once

#include <cstddef>
#include <vector>

#include "ckks/context.hpp"

namespace ckks {

// One polynomial stored as `limbs` consecutive arrays of N residues, limb i
// being modulo prime number i of the context. The storage is a single contiguous block, which is the
// layout a GPU port wants.
class RnsPoly {
 public:
  RnsPoly() = default;
  RnsPoly(std::size_t n, std::size_t limbs, bool ntt_form)
      : n_(n), limbs_(limbs), ntt_form_(ntt_form), data_(n * limbs, 0) {}

  std::size_t n() const { return n_; }
  std::size_t limbs() const { return limbs_; }
  bool ntt_form() const { return ntt_form_; }
  void set_ntt_form(bool value) { ntt_form_ = value; }

  u64* limb(std::size_t i) { return data_.data() + i * n_; }
  const u64* limb(std::size_t i) const { return data_.data() + i * n_; }

  // Reduces modulo the first `limbs` primes by forgetting the other limbs.
  void keep_limbs(std::size_t limbs);

  bool operator==(const RnsPoly&) const = default;

 private:
  std::size_t n_ = 0;
  std::size_t limbs_ = 0;
  bool ntt_form_ = false;
  std::vector<u64> data_;
};

// Reduces small signed coefficients modulo each of the first `limbs` primes.
RnsPoly from_signed(const Context& ctx, const std::vector<i64>& coeffs, std::size_t limbs);

// Same, directly in NTT form.
RnsPoly from_signed_ntt(const Context& ctx, const std::vector<i64>& coeffs, std::size_t limbs);

// A copy reduced modulo the first `limbs` primes.
RnsPoly first_limbs(const RnsPoly& p, std::size_t limbs);

void to_ntt(const Context& ctx, RnsPoly& p);
void from_ntt(const Context& ctx, RnsPoly& p);

// Element-wise operations: a = a op b. Operands must have the same number of
// limbs and be in the same form; mul_inplace also requires NTT form.
void add_inplace(const Context& ctx, RnsPoly& a, const RnsPoly& b);
void sub_inplace(const Context& ctx, RnsPoly& a, const RnsPoly& b);
void mul_inplace(const Context& ctx, RnsPoly& a, const RnsPoly& b);
// acc += a * b, all in NTT form.
void mul_add_inplace(const Context& ctx, RnsPoly& acc, const RnsPoly& a, const RnsPoly& b);

// Moves residues from one prime to another: reads each of the N values of `in`
// (coefficient form, modulo prime number `from`) as the integer of smallest
// magnitude, and writes it modulo prime number `to`, in NTT form.
void convert_centered(const Context& ctx, std::size_t from, const u64* in, std::size_t to,
                      u64* out);

// Divides by one prime and removes it from the basis. The value to divide has
// residues `p` modulo the first primes and `residues` modulo prime number
// `dropped`, all in NTT form. Leaves the quotient, rounded to nearest, in p.
void divide_by_prime(const Context& ctx, RnsPoly& p, std::size_t dropped,
                     std::vector<u64> residues);

// The case where the divisor is the last prime of p, as rescaling needs.
void divide_by_last_prime(const Context& ctx, RnsPoly& p);

// Applies the ring automorphism X -> X^g, for odd g. Expects NTT form.
RnsPoly automorphism(const Context& ctx, const RnsPoly& p, u64 g);

}  // namespace ckks
