// CKKS encoding: vectors of complex numbers <-> integer polynomials.
#pragma once

#include <complex>
#include <vector>

#include "ckks/context.hpp"
#include "ckks/poly.hpp"

namespace ckks {

// A message polynomial. It represents the slot values multiplied by `scale`.
struct Plaintext {
  RnsPoly poly;  // NTT form
  double scale = 0;
};

// Slot j of a real polynomial m is m(zeta^(5^j)) with zeta = exp(i*pi/N).
// This is a ring homomorphism, so polynomial products act slot by slot. The
// powers of 5 make X -> X^5 rotate the slots by one position.
class Encoder {
 public:
  explicit Encoder(const Context& ctx);

  // Encodes up to N/2 values; missing ones are zero. `limbs` = 0 means all.
  Plaintext encode(const std::vector<std::complex<double>>& values, double scale,
                   std::size_t limbs = 0) const;
  Plaintext encode(const std::vector<std::complex<double>>& values) const {
    return encode(values, ctx_.scale());
  }
  std::vector<std::complex<double>> decode(const Plaintext& pt) const;

 private:
  void embed(std::vector<std::complex<double>>& v) const;          // coefficients -> slots
  void embed_inverse(std::vector<std::complex<double>>& v) const;  // slots -> coefficients

  const Context& ctx_;
  std::vector<std::size_t> powers_of_5_;           // 5^j mod 2N
  std::vector<std::complex<double>> zeta_powers_;  // zeta^k for k in [0, 2N)
};

// Lifts each coefficient from RNS to the integer in (-Q/2, Q/2), as a double.
// Expects coefficient (non-NTT) form.
std::vector<double> to_centered_doubles(const Context& ctx, const RnsPoly& p);

}  // namespace ckks
