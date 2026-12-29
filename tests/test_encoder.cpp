#include <cmath>
#include <numbers>
#include <random>

#include "check.hpp"
#include "ckks/encoder.hpp"
#include "slots.hpp"

using namespace ckks;

int main() {
  std::mt19937_64 rng(3);

  // Decoding must match its definition: slot j = m(zeta^(5^j)) / scale.
  {
    const Context ctx(Params{6, {50, 40}, 40, true});
    const Encoder encoder(ctx);
    std::uniform_int_distribution<i64> d(-(i64{1} << 40), i64{1} << 40);
    std::vector<i64> m(ctx.n());
    for (i64& c : m) c = d(rng);
    const Plaintext pt{from_signed(ctx, m, 2), ctx.scale()};
    const std::vector<Complex> got = encoder.decode(pt);

    std::size_t power = 1;
    for (std::size_t j = 0; j < ctx.slots(); ++j) {
      Complex expected = 0;
      for (std::size_t k = 0; k < ctx.n(); ++k)
        expected += static_cast<double>(m[k]) *
                    std::polar(1.0, std::numbers::pi * static_cast<double>(power * k % (2 * ctx.n())) /
                                        static_cast<double>(ctx.n()));
      CHECK_LT(std::abs(got[j] - expected / ctx.scale()), 1e-11);
      power = power * 5 % (2 * ctx.n());
    }
  }

  // RNS -> centered integer, on both signs and with values wider than a limb.
  {
    const Context ctx(Params{4, {30, 30, 30}, 20, true});
    std::vector<i64> m(ctx.n(), 0);
    const i64 cases[] = {0, 1, -1, 12345, -12345, i64{1} << 52, -(i64{1} << 52), i64{3} << 45};
    std::copy(std::begin(cases), std::end(cases), m.begin());
    const std::vector<double> back = to_centered_doubles(ctx, from_signed(ctx, m, 3));
    for (std::size_t i = 0; i < m.size(); ++i) CHECK(back[i] == static_cast<double>(m[i]));
  }

  // Full size ring.
  const Context ctx(Params{});
  const Encoder encoder(ctx);
  const std::vector<Complex> x = random_slots(ctx.slots(), rng);
  const std::vector<Complex> y = random_slots(ctx.slots(), rng);
  const Plaintext px = encoder.encode(x), py = encoder.encode(y);
  CHECK_LT(max_error(encoder.decode(px), x), 1e-9);

  // Fewer values than slots: the rest is zero.
  {
    const std::vector<Complex> few = random_slots(5, rng);
    std::vector<Complex> padded = few;
    padded.resize(ctx.slots());
    CHECK_LT(max_error(encoder.decode(encoder.encode(few)), padded), 1e-9);
  }

  // Polynomial product = slot-wise product, polynomial sum = slot-wise sum.
  {
    std::vector<Complex> xy(x), x_plus_y(x);
    for (std::size_t i = 0; i < x.size(); ++i) {
      xy[i] *= y[i];
      x_plus_y[i] += y[i];
    }
    Plaintext product{px.poly, px.scale * py.scale};
    mul_inplace(ctx, product.poly, py.poly);
    CHECK_LT(max_error(encoder.decode(product), xy), 1e-8);

    // Dividing by the last prime divides the encoded value by it.
    divide_by_last_prime(ctx, product.poly);
    product.scale /= static_cast<double>(ctx.modulus(ctx.max_limbs() - 1).value());
    CHECK(product.poly.limbs() == ctx.max_limbs() - 1);
    CHECK_LT(max_error(encoder.decode(product), xy), 1e-8);

    Plaintext sum = px;
    add_inplace(ctx, sum.poly, py.poly);
    CHECK_LT(max_error(encoder.decode(sum), x_plus_y), 1e-9);
  }

  // Rounded division, checked exactly on every coefficient.
  {
    const Context small(Params{4, {40, 30}, 20, true});
    const i64 q = static_cast<i64>(small.modulus(1).value());
    std::uniform_int_distribution<i64> d(-(i64{1} << 60), i64{1} << 60);
    std::vector<i64> m(small.n()), expected(small.n());
    for (std::size_t i = 0; i < m.size(); ++i) {
      m[i] = d(rng);
      const i64 shifted = m[i] + q / 2;
      expected[i] = shifted >= 0 ? shifted / q : -((-shifted + q - 1) / q);
    }
    RnsPoly p = from_signed(small, m, 2);
    to_ntt(small, p);
    divide_by_last_prime(small, p);
    from_ntt(small, p);
    CHECK(p == from_signed(small, expected, 1));
  }

  CHECK_THROWS(encoder.encode(random_slots(ctx.slots() + 1, rng)));
  CHECK_THROWS(encoder.encode({Complex(1e30, 0)}));
  CHECK_THROWS(encoder.encode({Complex(NAN, 0)}));
  CHECK_THROWS(encoder.encode({1.0}, ctx.scale(), ctx.max_limbs() + 1));
  RnsPoly coefficient_form(ctx.n(), ctx.max_limbs(), false);
  CHECK_THROWS((add_inplace(ctx, coefficient_form, px.poly), 0));
  return report("encoder");
}
