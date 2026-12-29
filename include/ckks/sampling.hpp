// Randomness: a ChaCha20-based generator and the distributions CKKS needs.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "ckks/context.hpp"
#include "ckks/poly.hpp"

namespace ckks {

using ChaChaState = std::array<std::uint32_t, 16>;

// The ChaCha20 block function of RFC 8439.
ChaChaState chacha20_block(const ChaChaState& input);

// Cryptographic generator: the ChaCha20 keystream under a secret seed.
class Prng {
 public:
  using Seed = std::array<std::uint32_t, 8>;

  Prng();                            // seeded by the operating system
  explicit Prng(const Seed& seed);   // reproducible, for tests only

  u64 next();

 private:
  ChaChaState state_{};
  ChaChaState block_{};
  std::size_t used_ = 16;  // words of block_ already handed out
};

// Standard deviation of the error distribution, sqrt(21/2) = 3.24.
inline constexpr double kErrorStdDev = 3.2403703492039302;

// N coefficients drawn uniformly from {-1, 0, 1}.
std::vector<i64> sample_ternary(std::size_t n, Prng& prng);

// N coefficients from the centered binomial distribution with parameter 21,
// which stands in for a discrete Gaussian without any floating point.
std::vector<i64> sample_error(std::size_t n, Prng& prng);

// A uniform polynomial. Uniform residues are uniform in both forms, so this
// one is directly in NTT form.
RnsPoly sample_uniform(const Context& ctx, std::size_t limbs, Prng& prng);

}  // namespace ckks
