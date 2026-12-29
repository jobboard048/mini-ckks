#include "ckks/context.hpp"

#include <cmath>
#include <map>
#include <string>

namespace ckks {

namespace {

// The ciphertext primes followed by the special prime.
std::vector<NttPrime> choose_primes(const Params& params) {
  std::vector<int> all_bits = params.prime_bits;
  all_bits.push_back(params.special_prime_bits);
  // Primes of equal size are generated together so that they are distinct.
  std::map<int, std::size_t> count;
  for (int bits : all_bits) ++count[bits];
  std::map<int, std::vector<u64>> pool;
  std::vector<u64> used;
  for (const auto& [bits, k] : count) {
    pool[bits] = generate_ntt_primes(bits, params.log_n, k, used);
    used.insert(used.end(), pool[bits].begin(), pool[bits].end());
  }
  std::map<int, std::size_t> next;
  std::vector<NttPrime> primes;
  for (int bits : all_bits) primes.push_back({pool[bits][next[bits]++], 0});
  return primes;
}

}  // namespace

int max_log_q_128(int log_n) {
  switch (log_n) {
    case 10: return 27;
    case 11: return 54;
    case 12: return 109;
    case 13: return 218;
    case 14: return 438;
    case 15: return 881;
    default: return 0;
  }
}

Context::Context(const Params& params) : Context([&] {
  std::vector<NttPrime> primes = choose_primes(params);
  const NttPrime special = primes.back();
  primes.pop_back();
  return Context(params.log_n, primes, special, std::ldexp(1.0, params.log_scale),
                 params.allow_insecure);
}()) {}

Context::Context(int log_n, const std::vector<NttPrime>& ciphertext_primes, NttPrime special,
                 double scale, bool allow_insecure)
    : log_n_(log_n), scale_(scale), max_limbs_(ciphertext_primes.size()) {
  std::vector<NttPrime> primes = ciphertext_primes;
  if (log_n < 2 || log_n > 17) throw std::invalid_argument("Context: log_n must be in [2, 17]");
  if (primes.empty()) throw std::invalid_argument("Context: at least one prime is needed");
  if (!(scale >= 1.0)) throw std::invalid_argument("Context: scale must be at least 1");

  if (special.q != 0) {
    for (const NttPrime& p : primes)
      if (special.q < p.q / 2)
        throw std::invalid_argument("Context: the special prime is too small");
    primes.push_back(special);
  }

  for (std::size_t i = 0; i < primes.size(); ++i) {
    if (!is_prime(primes[i].q)) throw std::invalid_argument("Context: modulus is not prime");
    for (std::size_t j = 0; j < i; ++j)
      if (primes[i].q == primes[j].q) throw std::invalid_argument("Context: repeated prime");
    ntt_.emplace_back(log_n, Modulus(primes[i].q), primes[i].psi);
  }

  // Keys are encryptions modulo Q*P, so the security limit applies to Q*P.
  const double log_q = log2_q(total_limbs());
  if (!allow_insecure && log_q > max_log_q_128(log_n))
    throw std::invalid_argument("Context: log2(QP) = " + std::to_string(log_q) +
                                " exceeds the 128-bit security limit of " +
                                std::to_string(max_log_q_128(log_n)) + " for log2(N) = " +
                                std::to_string(log_n));
}

double Context::log2_q(std::size_t limbs) const {
  double sum = 0;
  for (std::size_t i = 0; i < limbs; ++i)
    sum += std::log2(static_cast<double>(modulus(i).value()));
  return sum;
}

}  // namespace ckks
