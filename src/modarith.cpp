#include "ckks/modarith.hpp"

#include <algorithm>

namespace ckks {

namespace {

// Plain 128-bit remainder: is_prime must also accept moduli above 2^62.
u64 mul_mod_slow(u64 a, u64 b, u64 n) { return static_cast<u64>(u128{a} * b % n); }

u64 pow_mod_slow(u64 base, u64 exp, u64 n) {
  u64 result = 1;
  base %= n;
  for (; exp != 0; exp >>= 1) {
    if (exp & 1) result = mul_mod_slow(result, base, n);
    base = mul_mod_slow(base, base, n);
  }
  return result;
}

}  // namespace

bool is_prime(u64 n) {
  // Miller-Rabin with the first 12 primes as bases is exact below 3.3e24.
  static constexpr u64 kBases[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
  if (n < 2) return false;
  for (u64 p : kBases)
    if (n % p == 0) return n == p;

  u64 d = n - 1;
  int r = 0;
  while ((d & 1) == 0) {
    d >>= 1;
    ++r;
  }
  for (u64 a : kBases) {
    u64 x = pow_mod_slow(a, d, n);
    if (x == 1 || x == n - 1) continue;
    bool composite = true;
    for (int i = 1; i < r && composite; ++i) {
      x = mul_mod_slow(x, x, n);
      if (x == n - 1) composite = false;
    }
    if (composite) return false;
  }
  return true;
}

std::vector<u64> generate_ntt_primes(int bits, int log_n, std::size_t count,
                                     const std::vector<u64>& exclude) {
  if (log_n < 1 || log_n > 20) throw std::invalid_argument("generate_ntt_primes: bad log_n");
  if (bits < log_n + 3 || bits > 61)
    throw std::invalid_argument("generate_ntt_primes: bits must be in [log_n + 3, 61]");

  const u64 step = u64{1} << (log_n + 1);
  const u64 center = (u64{1} << bits) + 1;  // = 1 (mod step)
  const u64 max_offset = (u64{1} << (bits - 1)) / step;

  std::vector<u64> primes;
  auto consider = [&](u64 q) {
    if (primes.size() < count && is_prime(q) &&
        std::find(exclude.begin(), exclude.end(), q) == exclude.end())
      primes.push_back(q);
  };
  // Walk outwards from 2^bits, one candidate on each side at a time.
  for (u64 k = 1; k < max_offset && primes.size() < count; ++k) {
    consider(center - k * step);
    if (((center + k * step) >> 62) == 0) consider(center + k * step);
  }
  if (primes.size() < count) throw std::runtime_error("generate_ntt_primes: not enough primes");
  return primes;
}

u64 find_primitive_root(const Modulus& q, int log_n) {
  const u64 order = u64{1} << (log_n + 1);
  if ((q.value() - 1) % order != 0)
    throw std::invalid_argument("find_primitive_root: q != 1 (mod 2N)");
  const u64 cofactor = (q.value() - 1) / order;
  for (u64 x = 2; x < q.value(); ++x) {
    const u64 psi = q.pow(x, cofactor);
    // The order divides 2N = 2^k, so psi^N = -1 means it is exactly 2N.
    if (q.pow(psi, order / 2) == q.value() - 1) return psi;
  }
  throw std::runtime_error("find_primitive_root: none found (is q prime?)");
}

}  // namespace ckks
