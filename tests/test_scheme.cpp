#include <cmath>
#include <functional>
#include <random>

#include "check.hpp"
#include "ckks/scheme.hpp"
#include "slots.hpp"

using namespace ckks;

int main() {
  const Context ctx(Params{});
  const Encoder encoder(ctx);
  std::mt19937_64 rng(4);
  Prng prng(Prng::Seed{5});

  const SecretKey sk = generate_secret_key(ctx, prng);
  const PublicKey pk = generate_public_key(ctx, sk, prng);
  auto enc = [&](const Slots& v) { return encrypt(ctx, pk, encoder.encode(v), prng); };
  auto dec = [&](const Ciphertext& ct) { return encoder.decode(decrypt(ctx, sk, ct)); };

  const Slots x = random_slots(ctx.slots(), rng), y = random_slots(ctx.slots(), rng);
  const Ciphertext cx = enc(x), cy = enc(y);
  const Slots xy = zip(x, y, std::multiplies<>());

  // Fresh noise is e_pk*v + e_0 + e_1*s. Its size must match the theory in both
  // directions: too little noise would mean that encryption is broken.
  const double n = static_cast<double>(ctx.n());
  const double predicted_rms =
      kErrorStdDev * std::sqrt(n * (1 + 4 * n / 3)) / ctx.scale();
  const double fresh_rms = rms_error(dec(cx), x);
  std::cout << "fresh noise rms: measured " << fresh_rms << ", predicted " << predicted_rms << "\n";
  CHECK_LT(fresh_rms, 1.2 * predicted_rms);
  CHECK_LT(predicted_rms, 1.2 * fresh_rms);

  // Encryption is randomized, and the wrong key gives garbage.
  CHECK(!(enc(x).parts[0] == cx.parts[0]));
  const SecretKey other = generate_secret_key(ctx, prng);
  CHECK_LT(1.0, rms_error(encoder.decode(decrypt(ctx, other, cx)), x));

  // Linear operations.
  CHECK_LT(max_error(dec(add(ctx, cx, cy)), zip(x, y, std::plus<>())), 1e-6);
  CHECK_LT(max_error(dec(sub(ctx, cx, cy)), zip(x, y, std::minus<>())), 1e-6);
  CHECK_LT(max_error(dec(add_plain(ctx, cx, encoder.encode(y))), zip(x, y, std::plus<>())), 1e-6);

  // Multiplications, before and after rescaling.
  const Ciphertext raw = multiply(ctx, cx, cy);
  CHECK(raw.parts.size() == 3 && raw.limbs() == 4);
  CHECK_LT(max_error(dec(raw), xy), 1e-6);
  const Ciphertext product = rescale(ctx, raw);
  CHECK(product.limbs() == 3);
  CHECK_LT(std::abs(product.scale / ctx.scale() - 1), 1e-4);
  std::cout << "product max error: " << max_error(dec(product), xy) << "\n";
  CHECK_LT(max_error(dec(product), xy), 1e-5);

  // Adding ciphertexts with different numbers of parts, both ways round.
  {
    // Bring y to the level and exact scale of the product by multiplying by 1.
    const Slots ones(ctx.slots(), 1.0);
    const Ciphertext y_low = rescale(ctx, multiply_plain(ctx, cy, encoder.encode(ones)));
    CHECK(y_low.scale == product.scale);
    const Slots sum = zip(xy, y, std::plus<>()), diff = zip(y, xy, std::minus<>());
    CHECK_LT(max_error(dec(add(ctx, product, y_low)), sum), 1e-5);
    CHECK_LT(max_error(dec(add(ctx, y_low, product)), sum), 1e-5);
    CHECK_LT(max_error(dec(sub(ctx, y_low, product)), diff), 1e-5);
  }

  // Use every level: ((x*y)*y)*y with plaintext factors.
  {
    Ciphertext ct = cx;
    Slots expected = x;
    while (ct.limbs() > 1) {
      ct = rescale(ctx, multiply_plain(ctx, ct, encoder.encode(y, ctx.scale(), ct.limbs())));
      expected = zip(expected, y, std::multiplies<>());
    }
    std::cout << "3 plaintext products, max error: " << max_error(dec(ct), expected) << "\n";
    CHECK_LT(max_error(dec(ct), expected), 1e-5);
    CHECK_THROWS(rescale(ctx, ct));
    CHECK_THROWS(multiply(ctx, ct, ct));  // scale 2^80 > q_0
  }

  // Ciphertext depth 2 without relinearization: x*x*x has four parts. Rounding
  // errors get multiplied by s^3, so precision drops. test_keyswitch does the same with relinearization.
  {
    const Ciphertext x2 = rescale(ctx, multiply(ctx, cx, cx));
    const Ciphertext x3 = rescale(ctx, multiply(ctx, x2, drop_to_limbs(cx, x2.limbs())));
    CHECK(x3.parts.size() == 4 && x3.limbs() == 2);
    const Slots expected = zip(zip(x, x, std::multiplies<>()), x, std::multiplies<>());
    std::cout << "x^3 max error: " << max_error(dec(x3), expected) << "\n";
    CHECK_LT(max_error(dec(x3), expected), 1e-2);
  }

  // Misuse is refused instead of giving a wrong answer.
  CHECK_THROWS(add(ctx, cx, product));                    // different levels
  CHECK_THROWS(add(ctx, drop_to_limbs(cx, 3), product));  // different scales
  CHECK_THROWS(multiply(ctx, cx, drop_to_limbs(cy, 2)));
  CHECK_THROWS(Context(Params{12, {60, 40, 40}, 40, false}));  // insecure parameters
  return report("scheme");
}
