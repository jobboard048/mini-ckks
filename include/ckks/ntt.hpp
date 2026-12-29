// Negacyclic number theoretic transform over Z_q[X]/(X^N + 1).
#pragma once

#include <cstddef>
#include <vector>

#include "ckks/modarith.hpp"

namespace ckks {

// Reverses the lowest `bits` bits of x.
CKKS_HD inline std::size_t bit_reverse(std::size_t x, int bits) {
  std::size_t r = 0;
  for (int i = 0; i < bits; ++i) {
    r = (r << 1) | (x & 1);
    x >>= 1;
  }
  return r;
}

// The two steps that transforms are made of, shared by the CPU and GPU versions.
//
// Cooley-Tukey, for the forward transform. x and y stay in [0, 4q) (Harvey's
// lazy reduction).
CKKS_HD inline void forward_butterfly(u64& x, u64& y, const ShoupConstant& w, u64 q) {
  const u64 two_q = 2 * q;
  const u64 u = x >= two_q ? x - two_q : x;
  const u64 v = w.mul_lazy(y, q);
  x = u + v;
  y = u + two_q - v;
}
// Brings a value from [0, 4q) back to [0, q).
CKKS_HD inline u64 reduce_4q(u64 v, u64 q) {
  if (v >= 2 * q) v -= 2 * q;
  return v >= q ? v - q : v;
}
// Gentleman-Sande, for the inverse transform. x and y stay in [0, 2q).
CKKS_HD inline void inverse_butterfly(u64& x, u64& y, const ShoupConstant& w, u64 q) {
  const u64 two_q = 2 * q;
  const u64 sum = x + y;
  const u64 difference = x + two_q - y;
  x = sum >= two_q ? sum - two_q : sum;
  y = w.mul_lazy(difference, q);
}

// Twiddle factors for one prime. After forward(), entry i holds the polynomial
// evaluated at psi^(2*bit_reverse(i) + 1), so multiplying two transformed
// polynomials entry by entry multiplies them modulo X^N + 1.
class NttTables {
 public:
  // psi must have order 2N modulo q. Pass 0 to have one chosen.
  NttTables(int log_n, const Modulus& q, u64 psi = 0);

  // Both transforms work in place on N coefficients in [0, q) and return
  // values in [0, q).
  void forward(u64* a) const;
  void inverse(u64* a) const;

  u64 psi() const { return psi_; }
  const Modulus& modulus() const { return q_; }

  // The tables themselves, for the GPU version.
  const std::vector<ShoupConstant>& roots() const { return roots_; }
  const std::vector<ShoupConstant>& inv_roots() const { return inv_roots_; }
  const ShoupConstant& inv_n() const { return inv_n_; }

 private:
  int log_n_;
  Modulus q_;
  u64 psi_;
  std::vector<ShoupConstant> roots_;      // roots_[i] = psi^bit_reverse(i)
  std::vector<ShoupConstant> inv_roots_;  // inv_roots_[i] = psi^-bit_reverse(i)
  ShoupConstant inv_n_;
};

}  // namespace ckks
