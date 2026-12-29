#include <random>
#include <vector>

#include "check.hpp"
#include "ckks/ntt.hpp"

using namespace ckks;

namespace {

std::vector<u64> random_poly(std::size_t n, u64 q, std::mt19937_64& rng) {
  std::vector<u64> a(n);
  for (u64& v : a) v = rng() % q;
  return a;
}

// Product modulo X^N + 1 straight from the definition.
std::vector<u64> schoolbook(const std::vector<u64>& a, const std::vector<u64>& b,
                            const Modulus& q) {
  const std::size_t n = a.size();
  std::vector<u64> c(n, 0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      const u64 p = q.mul(a[i], b[j]);
      u64& out = c[(i + j) % n];
      out = i + j < n ? q.add(out, p) : q.sub(out, p);
    }
  return c;
}

std::vector<u64> ntt_product(std::vector<u64> a, std::vector<u64> b, const NttTables& ntt) {
  ntt.forward(a.data());
  ntt.forward(b.data());
  for (std::size_t i = 0; i < a.size(); ++i) a[i] = ntt.modulus().mul(a[i], b[i]);
  ntt.inverse(a.data());
  return a;
}

}  // namespace

int main() {
  std::mt19937_64 rng(2);

  for (int bits : {20, 40, 60, 61}) {
    // Small ring: every output must be the documented evaluation.
    {
      const int log_n = 6;
      const std::size_t n = 64;
      const Modulus q(generate_ntt_primes(bits, log_n, 1)[0]);
      const NttTables ntt(log_n, q);
      const std::vector<u64> a = random_poly(n, q.value(), rng);
      std::vector<u64> fa = a;
      ntt.forward(fa.data());
      for (std::size_t i = 0; i < n; ++i) {
        const u64 x = q.pow(ntt.psi(), 2 * bit_reverse(i, log_n) + 1);
        u64 value = 0;
        for (std::size_t k = n; k-- > 0;) value = q.add(q.mul(value, x), a[k]);
        CHECK(fa[i] == value);
      }
    }
    // Medium ring: products against the schoolbook method.
    {
      const int log_n = 10;
      const std::size_t n = 1024;
      const Modulus q(generate_ntt_primes(bits, log_n, 1)[0]);
      const NttTables ntt(log_n, q);
      std::vector<u64> a = random_poly(n, q.value(), rng);
      const std::vector<u64> b = random_poly(n, q.value(), rng);
      CHECK(ntt_product(a, b, ntt) == schoolbook(a, b, q));
      // All coefficients at q - 1 stress the lazy reduction bounds.
      a.assign(n, q.value() - 1);
      CHECK(ntt_product(a, a, ntt) == schoolbook(a, a, q));
    }
  }

  // Full size: round trip, and X^i * X^j = -X^(i+j-N) when i + j >= N.
  for (int log_n : {13, 14, 15}) {
    const std::size_t n = std::size_t{1} << log_n;
    const Modulus q(generate_ntt_primes(60, log_n, 1)[0]);
    const NttTables ntt(log_n, q);
    const std::vector<u64> a = random_poly(n, q.value(), rng);
    std::vector<u64> b = a;
    ntt.forward(b.data());
    CHECK(a != b);
    ntt.inverse(b.data());
    CHECK(a == b);

    std::vector<u64> x(n, 0), y(n, 0), expected(n, 0);
    x[n - 3] = 1;
    y[10] = 1;
    expected[7] = q.value() - 1;
    CHECK(ntt_product(x, y, ntt) == expected);
  }

  const Modulus q(generate_ntt_primes(40, 10, 1)[0]);
  CHECK_THROWS(NttTables(10, q, 1));  // 1 is not a primitive root
  CHECK_THROWS(NttTables(30, q));     // q != 1 (mod 2^31)
  return report("ntt");
}
