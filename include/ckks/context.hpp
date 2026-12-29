// Scheme parameters and the tables derived from them.
#pragma once

#include <cstddef>
#include <vector>

#include "ckks/modarith.hpp"
#include "ckks/ntt.hpp"

namespace ckks {

struct Params {
  int log_n = 14;
  // Bit sizes of the RNS primes q_0, q_1, ..., q_L. Rescaling consumes them
  // from the back, so q_0 is the one left at the end: make it larger than the
  // scale to leave room for the integer part of the result.
  std::vector<int> prime_bits = {60, 40, 40, 40};
  int log_scale = 40;
  // Skips the security check. Only for tests on small rings.
  bool allow_insecure = false;
  // Bit size of the special prime P that key switching works with. Its noise is
  // divided by P, so P should be at least as large as every other prime.
  int special_prime_bits = 61;
};

// Largest log2(Q) giving 128-bit classical security with a uniform ternary
// secret, from the Homomorphic Encryption Standard. Returns 0 if log_n is not
// covered.
int max_log_q_128(int log_n);

// An NTT prime together with the 2N-th root of unity to use.
struct NttPrime {
  u64 q;
  u64 psi;  // 0 = choose one
};

class Context {
 public:
  explicit Context(const Params& params);
  // `special` is the special prime, or {0, 0} to do without key switching.
  Context(int log_n, const std::vector<NttPrime>& primes, NttPrime special, double scale,
          bool allow_insecure = false);

  int log_n() const { return log_n_; }
  std::size_t n() const { return std::size_t{1} << log_n_; }
  std::size_t slots() const { return n() / 2; }
  double scale() const { return scale_; }

  // Number of ciphertext primes q_0, ..., q_L.
  std::size_t max_limbs() const { return max_limbs_; }
  // Same, plus one if there is a special prime. Keys have this many limbs, with
  // the special prime last: its index is max_limbs().
  std::size_t total_limbs() const { return ntt_.size(); }
  bool has_special_prime() const { return total_limbs() > max_limbs(); }

  // Prime number i, for i < total_limbs().
  const Modulus& modulus(std::size_t i) const { return ntt_[i].modulus(); }
  const NttTables& ntt(std::size_t i) const { return ntt_[i]; }

  // log2 of the product of the first `limbs` primes
  double log2_q(std::size_t limbs) const;

 private:
  int log_n_;
  double scale_;
  std::size_t max_limbs_;
  std::vector<NttTables> ntt_;
};

}  // namespace ckks
