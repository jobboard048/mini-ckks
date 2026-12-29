#include <cmath>
#include <functional>
#include <random>

#include "check.hpp"
#include "ckks/keyswitch.hpp"
#include "slots.hpp"

using namespace ckks;

namespace {

double coefficient_rms(const Context& ctx, RnsPoly p) {
  from_ntt(ctx, p);
  double sum = 0;
  for (double c : to_centered_doubles(ctx, p)) sum += c * c;
  return std::sqrt(sum / static_cast<double>(p.n()));
}

// The automorphism against its definition: X^k goes to X^(g*k), and X^N = -1.
void test_automorphism(std::mt19937_64& rng) {
  const Context ctx(Params{5, {40, 30}, 20, true});
  const std::size_t n = ctx.n();
  std::uniform_int_distribution<i64> d(-1000000, 1000000);
  std::vector<i64> m(n);
  for (i64& c : m) c = d(rng);
  const RnsPoly p = from_signed_ntt(ctx, m, 2);

  for (u64 g = 1; g < 2 * n; g += 2) {
    std::vector<i64> expected(n);
    for (std::size_t k = 0; k < n; ++k) {
      const std::size_t e = g * k % (2 * n);
      expected[e % n] = e < n ? m[k] : -m[k];
    }
    CHECK(automorphism(ctx, p, g) == from_signed_ntt(ctx, expected, 2));
  }
  CHECK_THROWS(automorphism(ctx, p, 2));
}

// The error d0 + d1*s - c*s' has two sources: the key noise times the digits,
// divided by P, and the rounding of that division.
void test_noise(const Context& ctx, const SecretKey& sk, Prng& prng) {
  const SecretKey other = generate_secret_key(ctx, prng);
  const KeySwitchKey key = generate_key_switch_key(ctx, other.s, sk.s, prng);
  const double n = static_cast<double>(ctx.n());
  const double p = static_cast<double>(ctx.modulus(ctx.max_limbs()).value());

  for (std::size_t limbs = 1; limbs <= ctx.max_limbs(); ++limbs) {
    const RnsPoly c = sample_uniform(ctx, limbs, prng);
    auto [error, d1] = switch_key(ctx, c, key);
    CHECK(error.limbs() == limbs && d1.limbs() == limbs);
    mul_add_inplace(ctx, error, d1, first_limbs(sk.s, limbs));
    RnsPoly target = c;
    mul_inplace(ctx, target, first_limbs(other.s, limbs));
    sub_inplace(ctx, error, target);

    double variance = (1 + 2 * n / 3) / 12;  // rounding of d0 and d1
    for (std::size_t j = 0; j < limbs; ++j) {
      const double ratio = static_cast<double>(ctx.modulus(j).value()) / p;
      variance += n * kErrorStdDev * kErrorStdDev * ratio * ratio / 12;
    }
    const double predicted = std::sqrt(variance), measured = coefficient_rms(ctx, error);
    std::cout << "key switching noise, " << limbs << " limbs: measured " << measured
              << ", predicted " << predicted << "\n";
    CHECK_LT(measured, 1.1 * predicted);
    CHECK_LT(predicted, 1.1 * measured);
  }
}

}  // namespace

int main() {
  std::mt19937_64 rng(6);
  Prng prng(Prng::Seed{7});
  test_automorphism(rng);

  const Context ctx(Params{});
  const Encoder encoder(ctx);
  const SecretKey sk = generate_secret_key(ctx, prng);
  const PublicKey pk = generate_public_key(ctx, sk, prng);
  const KeySwitchKey relin_key = generate_relinearization_key(ctx, sk, prng);
  test_noise(ctx, sk, prng);

  auto enc = [&](const Slots& v) { return encrypt(ctx, pk, encoder.encode(v), prng); };
  auto dec = [&](const Ciphertext& ct) { return encoder.decode(decrypt(ctx, sk, ct)); };
  auto mul = [&](const Ciphertext& a, const Ciphertext& b) {
    return rescale(ctx, relinearize(ctx, multiply(ctx, a, b), relin_key));
  };
  const std::size_t slots = ctx.slots();
  const Slots x = random_slots(slots, rng), y = random_slots(slots, rng);
  const Ciphertext cx = enc(x), cy = enc(y);
  const Slots xy = zip(x, y, std::multiplies<>());

  // Relinearization keeps the message, the scale and the level.
  const Ciphertext raw = multiply(ctx, cx, cy);
  const Ciphertext relinearized = relinearize(ctx, raw, relin_key);
  CHECK(relinearized.parts.size() == 2 && relinearized.limbs() == raw.limbs());
  CHECK(relinearized.scale == raw.scale);
  CHECK_LT(max_error(dec(relinearized), xy), 1e-6);
  CHECK_LT(max_error(dec(relinearized), dec(raw)), 1e-9);

  // x^3 with and without relinearization: precision must improve a lot.
  {
    const Slots x3 = zip(zip(x, x, std::multiplies<>()), x, std::multiplies<>());
    const Ciphertext low_x = drop_to_limbs(cx, 3);
    const double without = max_error(
        dec(rescale(ctx, multiply(ctx, rescale(ctx, multiply(ctx, cx, cx)), low_x))), x3);
    const double with = max_error(dec(mul(mul(cx, cx), low_x)), x3);
    std::cout << "x^3 max error: " << without << " without relinearization, " << with
              << " with\n";
    CHECK_LT(with, 1e-5);
    CHECK_LT(100 * with, without);
  }

  // x^8 by repeated squaring uses every level.
  {
    Ciphertext ct = cx;
    Slots expected = x;
    while (ct.limbs() > 1) {
      ct = mul(ct, ct);
      expected = zip(expected, expected, std::multiplies<>());
    }
    CHECK(ct.parts.size() == 2);
    std::cout << "x^8 max error: " << max_error(dec(ct), expected) << "\n";
    CHECK_LT(max_error(dec(ct), expected), 1e-4);
  }

  // Rotations in both directions, at every level.
  const int half = static_cast<int>(slots / 2), last = static_cast<int>(slots) - 1;
  const GaloisKeys keys = generate_galois_keys(ctx, sk, {1, -1, 5, half, last, 0}, true, prng);
  CHECK(keys.size() == 5);  // -1 and last are the same rotation; 0 needs no key
  for (std::size_t limbs = ctx.max_limbs(); limbs >= 1; --limbs) {
    const Ciphertext ct = drop_to_limbs(cx, limbs);
    CHECK_LT(max_error(dec(rotate(ctx, ct, 1, keys)), rotated_left(x, 1)), 1e-6);
    CHECK_LT(max_error(dec(rotate(ctx, ct, -1, keys)), rotated_left(x, slots - 1)), 1e-6);
    CHECK_LT(max_error(dec(rotate(ctx, ct, 5, keys)), rotated_left(x, 5)), 1e-6);
    CHECK_LT(max_error(dec(rotate(ctx, ct, half, keys)), rotated_left(x, slots / 2)), 1e-6);
  }
  CHECK_LT(max_error(dec(rotate(ctx, cx, 0, keys)), x), 1e-6);
  CHECK_LT(max_error(dec(rotate(ctx, cx, 1 + 2 * static_cast<int>(slots), keys)),
                     rotated_left(x, 1)), 1e-6);
  CHECK_LT(max_error(dec(rotate(ctx, rotate(ctx, cx, 5, keys), -1, keys)), rotated_left(x, 4)),
           1e-6);

  Slots conjugated = x;
  for (Complex& v : conjugated) v = std::conj(v);
  CHECK_LT(max_error(dec(conjugate(ctx, cx, keys)), conjugated), 1e-6);

  // Everything together: an encrypted dot product. Adding a copy rotated by
  // 1, 2, 4, ... puts the sum of all slots in every slot.
  {
    std::vector<int> powers;
    for (int k = 1; k < static_cast<int>(slots); k *= 2) powers.push_back(k);
    const GaloisKeys power_keys = generate_galois_keys(ctx, sk, powers, false, prng);
    Ciphertext sum = mul(cx, cy);
    for (int k : powers) sum = add(ctx, sum, rotate(ctx, sum, k, power_keys));
    Complex expected = 0;
    for (const Complex& v : xy) expected += v;
    const double error = max_error(dec(sum), Slots(slots, expected));
    std::cout << "dot product of " << slots << " values: |result| " << std::abs(expected)
              << ", max error " << error << "\n";
    CHECK_LT(error, 1e-3);
  }

  // Misuse is refused.
  CHECK_THROWS(rotate(ctx, cx, 2, keys));             // no such key
  CHECK_THROWS(rotate(ctx, raw, 1, keys));            // three parts
  CHECK_THROWS(relinearize(ctx, cx, relin_key));      // already two parts
  CHECK_THROWS(relinearize(ctx, raw, KeySwitchKey{}));
  const Context no_special(ctx.log_n(), {{ctx.modulus(0).value(), 0}}, {0, 0}, ctx.scale());
  CHECK(!no_special.has_special_prime());
  CHECK_THROWS(generate_relinearization_key(no_special, generate_secret_key(no_special, prng), prng));
  CHECK_THROWS(Context(ctx.log_n(), {{ctx.modulus(0).value(), 0}}, {ctx.modulus(1).value(), 0},
                       ctx.scale()));  // special prime much smaller than q_0
  return report("keyswitch");
}
