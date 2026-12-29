// Negacyclic number theoretic transform over Z_q[X]/(X^N + 1).
#pragma once

#include <cstddef>
#include <vector>

#include "ckks/modarith.hpp"

namespace ckks {

// Reverses the lowest `bits` bits of x.
inline std::size_t bit_reverse(std::size_t x, int bits) {
  std::size_t r = 0;
  for (int i = 0; i < bits; ++i) {
    r = (r << 1) | (x & 1);
    x >>= 1;
  }
  return r;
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

 private:
  int log_n_;
  Modulus q_;
  u64 psi_;
  std::vector<ShoupConstant> roots_;      // roots_[i] = psi^bit_reverse(i)
  std::vector<ShoupConstant> inv_roots_;  // inv_roots_[i] = psi^-bit_reverse(i)
  ShoupConstant inv_n_;
};

}  // namespace ckks
