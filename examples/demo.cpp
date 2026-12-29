// Computes x*y + (x rotated left by one slot) on encrypted vectors.
#include <cstdio>

#include "ckks/keyswitch.hpp"

int main() {
  using namespace ckks;
  const Context ctx(Params{});
  const Encoder encoder(ctx);
  Prng prng;
  std::printf("N = %zu, %zu slots, log2(QP) = %.0f (limit for 128-bit security: %d)\n", ctx.n(),
              ctx.slots(), ctx.log2_q(ctx.total_limbs()), max_log_q_128(ctx.log_n()));

  // Client: generate keys and encrypt. The server receives everything but sk.
  const SecretKey sk = generate_secret_key(ctx, prng);
  const PublicKey pk = generate_public_key(ctx, sk, prng);
  const KeySwitchKey relin_key = generate_relinearization_key(ctx, sk, prng);
  const GaloisKeys rotation_keys = generate_galois_keys(ctx, sk, {1}, false, prng);
  const std::vector<std::complex<double>> x = {0.5, -1.25, 3.0, 0.1}, y = {2.0, 4.0, -0.5, 0.1};
  const Ciphertext cx = encrypt(ctx, pk, encoder.encode(x), prng);
  const Ciphertext cy = encrypt(ctx, pk, encoder.encode(y), prng);

  // Server: compute without the secret key. The product has scale 2^80 / q_3,
  // so x goes through a multiplication by 1 to reach that exact scale too.
  const Ciphertext product = rescale(ctx, relinearize(ctx, multiply(ctx, cx, cy), relin_key));
  const Ciphertext x_aligned = rescale(ctx, multiply_constant(ctx, cx, 1.0, ctx.scale()));
  const Ciphertext result = add(ctx, product, rotate(ctx, x_aligned, 1, rotation_keys));

  // Client: decrypt.
  const auto out = encoder.decode(decrypt(ctx, sk, result));
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double next = i + 1 < x.size() ? x[i + 1].real() : 0.0;
    const double expected = x[i].real() * y[i].real() + next;
    std::printf("slot %zu: %+.8f   expected %+.8f   error %.1e\n", i, out[i].real(), expected,
                out[i].real() - expected);
  }
}
