#include <algorithm>
#include <random>

#include "check.hpp"
#include "ckks/modarith.hpp"

using namespace ckks;

int main() {
  std::mt19937_64 rng(1);

  // Barrett and Shoup against the compiler's 128-bit remainder, over small,
  // medium and near-limit moduli, with extreme inputs included.
  const u64 top = (u64{1} << 62) - 1;
  for (u64 qv : {u64{3}, u64{17}, u64{65537}, (u64{1} << 40) + 1, (u64{1} << 61) - 1, top}) {
    const Modulus q(qv);
    const u64 edge[] = {0, 1, 2, qv - 1, qv, qv + 1, 2 * qv - 1, ~u64{0} - 1, ~u64{0}};
    for (u64 hi : edge)
      for (u64 lo : edge) {
        const u128 x = (u128{hi} << 64) | lo;
        CHECK(q.reduce(x) == static_cast<u64>(x % qv));
      }
    for (int i = 0; i < 200000; ++i) {
      const u128 x = (u128{rng()} << 64) | rng();
      CHECK(q.reduce(x) == static_cast<u64>(x % qv));
      const u64 a = rng() % qv, b = rng() % qv, any = rng();
      CHECK(q.mul(a, b) == static_cast<u64>(u128{a} * b % qv));
      CHECK(q.add(a, b) == static_cast<u64>((u128{a} + b) % qv));
      CHECK(q.add(q.sub(a, b), b) == a);
      CHECK(q.add(a, q.neg(a)) == 0);
      const ShoupConstant w(b, q);
      CHECK(w.mul_lazy(any, qv) < 2 * qv);
      CHECK(w.mul(any, qv) == static_cast<u64>(u128{any} * b % qv));
    }
  }

  const Modulus q((u64{1} << 61) - 1);
  CHECK(q.from_signed(-1) == q.value() - 1);
  CHECK(q.from_signed(INT64_MIN) == static_cast<u64>(q.value() - (u128{1} << 63) % q.value()));
  for (int i = 0; i < 1000; ++i) {
    const u64 a = 1 + rng() % (q.value() - 1);
    CHECK(q.mul(a, q.inv(a)) == 1);
  }
  CHECK_THROWS(q.inv(0));
  CHECK_THROWS(Modulus(u64{1} << 20));
  CHECK_THROWS(Modulus((u64{1} << 62) + 1));

  // Primality against trial division, then known hard cases.
  for (u64 n = 0; n < 5000; ++n) {
    bool expected = n >= 2;
    for (u64 d = 2; d * d <= n; ++d) expected = expected && n % d != 0;
    CHECK(is_prime(n) == expected);
  }
  CHECK(is_prime((u64{1} << 61) - 1));
  CHECK(is_prime(18446744073709551557u));   // largest 64-bit prime
  CHECK(!is_prime(3215031751u));            // strong pseudoprime to 2, 3, 5, 7
  CHECK(!is_prime(3825123056546413051u));   // strong pseudoprime to 2, ..., 23

  for (int log_n : {4, 12, 14, 16}) {
    std::vector<u64> primes = generate_ntt_primes(40, log_n, 8);
    const std::vector<u64> more = generate_ntt_primes(40, log_n, 4, primes);
    primes.insert(primes.end(), more.begin(), more.end());
    for (u64 p : primes) {
      CHECK(is_prime(p));
      CHECK(p % (u64{2} << log_n) == 1);
      const Modulus m(p);
      const u64 psi = find_primitive_root(m, log_n);
      CHECK(m.pow(psi, u64{1} << log_n) == p - 1);
    }
    std::sort(primes.begin(), primes.end());
    CHECK(std::adjacent_find(primes.begin(), primes.end()) == primes.end());
  }
  // Delayed reductions must not overflow, even with the largest values.
  {
    const Modulus largest(top);
    SumOfProducts sum;
    CHECK(sum.value(largest) == 0);
    u64 expected = 0;
    for (int i = 0; i < 100; ++i) {
      sum.add(top - 1, top - 1, largest);
      expected = largest.add(expected, largest.mul(top - 1, top - 1));
      CHECK(sum.value(largest) == expected);
    }
  }

  return report("modarith");
}
