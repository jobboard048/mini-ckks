#include <cmath>
#include <cstdlib>

#include "check.hpp"
#include "ckks/sampling.hpp"

using namespace ckks;

int main() {
  // Test vector from RFC 8439, section 2.3.2.
  const ChaChaState input = {0x61707865, 0x3320646e, 0x79622d32, 0x6b206574,
                             0x03020100, 0x07060504, 0x0b0a0908, 0x0f0e0d0c,
                             0x13121110, 0x17161514, 0x1b1a1918, 0x1f1e1d1c,
                             0x00000001, 0x09000000, 0x4a000000, 0x00000000};
  const ChaChaState expected = {0xe4e7f110, 0x15593bd1, 0x1fdd0f50, 0xc47120a3,
                                0xc7f4d1c7, 0x0368c033, 0x9aaa2204, 0x4e6cd4c3,
                                0x466482d2, 0x09aa9f07, 0x05d7c214, 0xa2028bd9,
                                0xd19c12b5, 0xb94e16de, 0xe883d0cb, 0x4e3c50a2};
  CHECK(chacha20_block(input) == expected);

  // Same seed, same stream; OS-seeded generators differ.
  Prng a(Prng::Seed{1, 2, 3}), b(Prng::Seed{1, 2, 3}), c(Prng::Seed{1, 2, 4});
  const u64 first = a.next();
  CHECK(first == b.next());
  CHECK(first != c.next());
  CHECK(Prng().next() != Prng().next());

  // Moments of each distribution, within about 6 standard errors.
  const std::size_t n = 1 << 20;
  const double root_n = std::sqrt(static_cast<double>(n));
  {
    std::size_t count[3] = {};
    for (i64 v : sample_ternary(n, a)) {
      CHECK(v >= -1 && v <= 1);
      ++count[v + 1];
    }
    for (std::size_t k : count)
      CHECK_LT(std::abs(static_cast<double>(k) - n / 3.0), 6 * 0.4714 * root_n);
  }
  {
    double sum = 0, squares = 0;
    for (i64 v : sample_error(n, a)) {
      CHECK(std::abs(v) <= 21);
      sum += static_cast<double>(v);
      squares += static_cast<double>(v * v);
    }
    CHECK_LT(std::abs(sum / n), 6 * kErrorStdDev / root_n);
    CHECK_LT(std::abs(squares / n - 10.5), 6 * 10.5 * std::sqrt(2.0) / root_n);
  }
  {
    const Context ctx(Params{});
    const RnsPoly p = sample_uniform(ctx, ctx.max_limbs(), a);
    for (std::size_t i = 0; i < p.limbs(); ++i) {
      const u64 q = ctx.modulus(i).value();
      double sum = 0;
      for (std::size_t j = 0; j < p.n(); ++j) {
        CHECK(p.limb(i)[j] < q);
        sum += static_cast<double>(p.limb(i)[j]) / static_cast<double>(q);
      }
      const double count = static_cast<double>(p.n());
      CHECK_LT(std::abs(sum / count - 0.5), 6 * std::sqrt(1.0 / 12) / std::sqrt(count));
    }
  }
  return report("sampling");
}
