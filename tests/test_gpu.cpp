// The GPU version against the CPU version: results must be the same residues,
// not just close values.
#include <map>
#include <random>
#include <string>

#include "check.hpp"
#include "ckks/gpu.hpp"

using namespace ckks;

namespace {

bool same(const Ciphertext& a, const Ciphertext& b) {
  return a.parts == b.parts && a.scale == b.scale;
}

// Uniform residues. Every other array starts with the extreme values, which
// stress the lazy reductions.
RnsPoly random_poly(const Context& ctx, std::size_t limbs, bool ntt_form, std::mt19937_64& rng) {
  RnsPoly p(ctx.n(), limbs, ntt_form);
  for (std::size_t i = 0; i < limbs; ++i) {
    const u64 q = ctx.modulus(i).value();
    for (std::size_t j = 0; j < ctx.n(); ++j) p.limb(i)[j] = rng() % q;
    if (i % 2 == 0)
      for (std::size_t j = 0; j < ctx.n() / 2; ++j) p.limb(i)[j] = j % 3 == 0 ? 0 : q - 1;
  }
  return p;
}

Ciphertext random_ciphertext(const Context& ctx, std::size_t parts, std::size_t limbs,
                             std::mt19937_64& rng) {
  Ciphertext ct;
  ct.scale = ctx.scale();
  for (std::size_t k = 0; k < parts; ++k)
    ct.parts.push_back(random_poly(ctx, limbs, /*ntt_form=*/true, rng));
  return ct;
}

std::vector<double> random_vector(std::size_t n, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> d(-1, 1);
  std::vector<double> v(n);
  for (double& x : v) x = d(rng);
  return v;
}

void test_ntt(const Context& ctx, const gpu::Engine& engine, std::mt19937_64& rng) {
  // All primes, the special one included.
  Ciphertext a;
  for (int k = 0; k < 2; ++k)
    a.parts.push_back(random_poly(ctx, ctx.total_limbs(), /*ntt_form=*/false, rng));
  Ciphertext transformed = a;
  for (RnsPoly& p : transformed.parts) to_ntt(ctx, p);

  const gpu::Ciphertext uploaded = engine.upload(a);
  CHECK(same(engine.download(uploaded), a));
  const gpu::Ciphertext forward = engine.to_ntt(uploaded);
  CHECK(same(engine.download(forward), transformed));
  CHECK(same(engine.download(engine.from_ntt(forward)), a));
  CHECK(same(engine.download(uploaded), a));  // arguments are left alone
  CHECK_THROWS(engine.to_ntt(forward));
  CHECK_THROWS(engine.from_ntt(uploaded));
}

void test_scheme(const Context& ctx, const gpu::Engine& engine, std::mt19937_64& rng) {
  Prng prng;
  const SecretKey sk = generate_secret_key(ctx, prng);
  const KeySwitchKey relin_key = generate_relinearization_key(ctx, sk, prng);
  const std::vector<int> steps = {1, 0, -2, 7};
  const GaloisKeys keys = generate_galois_keys(ctx, sk, steps, false, prng);
  const gpu::SwitchKey gpu_relin_key = engine.upload(relin_key);
  const gpu::GaloisKeys gpu_keys = engine.upload(keys);

  // Every level.
  for (std::size_t limbs = ctx.max_limbs(); limbs >= 1; --limbs) {
    const Ciphertext x = random_ciphertext(ctx, 2, limbs, rng);
    const gpu::Ciphertext gx = engine.upload(x);

    const std::vector<Ciphertext> expected = rotate_many(ctx, x, steps, keys);
    const std::vector<gpu::Ciphertext> rotated = engine.rotate_many(gx, steps, gpu_keys);
    CHECK(rotated.size() == steps.size());
    for (std::size_t i = 0; i < rotated.size(); ++i)
      CHECK(same(engine.download(rotated[i]), expected[i]));
    CHECK(same(engine.download(engine.rotate(gx, -2, gpu_keys)), expected[2]));

    if (limbs >= 2) {
      CHECK(same(engine.download(engine.rescale(gx)), rescale(ctx, x)));
      const Ciphertext three = random_ciphertext(ctx, 3, limbs, rng);
      CHECK(same(engine.download(engine.rescale(engine.upload(three))), rescale(ctx, three)));
      CHECK(same(engine.download(engine.square(gx, gpu_relin_key)), square(ctx, x, relin_key)));
    } else {
      CHECK_THROWS(engine.rescale(gx));
      CHECK_THROWS(engine.square(gx, gpu_relin_key));
    }
    CHECK(same(engine.download(gx), x));
  }

  const gpu::Ciphertext gx = engine.upload(random_ciphertext(ctx, 2, 1, rng));
  CHECK_THROWS(engine.rotate(gx, 3, gpu_keys));  // no such key
  CHECK_THROWS(engine.rotate(engine.upload(random_ciphertext(ctx, 3, 1, rng)), 1, gpu_keys));
  KeySwitchKey incomplete = relin_key;
  incomplete.a.pop_back();
  CHECK_THROWS(engine.upload(incomplete));
}

void test_linear(const Context& ctx, const gpu::Engine& engine, std::size_t rows,
                 std::size_t cols, std::size_t limbs, bool with_bias, std::mt19937_64& rng) {
  Prng prng;
  const Encoder encoder(ctx);
  const SecretKey sk = generate_secret_key(ctx, prng);
  const GaloisKeys keys =
      generate_galois_keys(ctx, sk, rotation_steps(plan_matrix(ctx, rows, cols)), false, prng);
  const Matrix weights{rows, cols, random_vector(rows * cols, rng)};
  const LinearLayer layer = encode_linear(
      ctx, encoder, weights, with_bias ? random_vector(rows, rng) : std::vector<double>(), limbs);

  const gpu::GaloisKeys gpu_keys = engine.upload(keys);
  gpu::LinearLayer gpu_layer = engine.upload(layer);
  // Twice with the same scale, since the encoded bias is reused, then with another.
  for (double factor : {1.0, 1.0, 0.75}) {
    Ciphertext x = random_ciphertext(ctx, 2, limbs, rng);
    x.scale *= factor;
    const gpu::Ciphertext gx = engine.upload(x);
    CHECK(same(engine.download(engine.apply_linear(gpu_layer, gx, gpu_keys)),
               apply_linear(ctx, encoder, layer, x, keys)));
    CHECK(same(engine.download(gx), x));
  }
  const gpu::Ciphertext wrong_level = engine.upload(random_ciphertext(ctx, 2, limbs - 1, rng));
  CHECK_THROWS(engine.apply_linear(gpu_layer, wrong_level, gpu_keys));
}

Context small_context(int log_n, std::vector<int> prime_bits, int special_bits) {
  Params params;
  params.log_n = log_n;
  params.prime_bits = std::move(prime_bits);
  params.special_prime_bits = special_bits;
  params.log_scale = 30;
  params.allow_insecure = true;
  return Context(params);
}

void test_all_sizes(std::mt19937_64& rng) {
  // The NTT is split differently for each size.
  for (int log_n : {2, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17}) {
    const Context ctx = small_context(log_n, {61, 40}, 61);
    test_ntt(ctx, gpu::Engine(ctx), rng);
  }
}

void test_all_schemes(std::mt19937_64& rng) {
  for (const Context& ctx : {small_context(6, {50, 40}, 55), small_context(11, {61, 40, 61}, 61),
                             small_context(10, std::vector<int>(15, 45), 50), Context(Params{})})
    test_scheme(ctx, gpu::Engine(ctx), rng);

  const Context ctx = small_context(9, std::vector<int>(16, 45), 50);
  CHECK_THROWS(gpu::Engine(ctx));  // more digits than the kernels support
}

void test_all_shapes(std::mt19937_64& rng) {
  const Context ctx = small_context(10, {50, 40, 40}, 55);
  const gpu::Engine engine(ctx);
  // Square, wide, tall, a single row, a single value, 32 baby steps.
  test_linear(ctx, engine, 16, 16, 3, true, rng);
  test_linear(ctx, engine, 5, 100, 3, true, rng);
  test_linear(ctx, engine, 60, 3, 2, false, rng);
  test_linear(ctx, engine, 1, 512, 2, true, rng);
  test_linear(ctx, engine, 1, 1, 3, true, rng);
  test_linear(ctx, engine, 500, 500, 2, true, rng);
}

void test_mnist_layers(std::mt19937_64& rng) {
  const Context ctx(Params{});
  const gpu::Engine engine(ctx);
  test_linear(ctx, engine, 64, 784, 4, true, rng);
  test_linear(ctx, engine, 10, 64, 2, true, rng);
}

}  // namespace

// Runs one part, or all of them without an argument.
int main(int argc, char** argv) {
  const std::map<std::string, void (*)(std::mt19937_64&)> parts = {
      {"ntt", test_all_sizes},
      {"scheme", test_all_schemes},
      {"linear", test_all_shapes},
      {"mnist", test_mnist_layers}};
  if (argc > 2 || (argc == 2 && !parts.contains(argv[1]))) {
    std::cerr << "usage: test_gpu [ntt | scheme | linear | mnist]\n";
    return 2;
  }
  std::cout << "device: " << gpu::Engine(small_context(5, {40}, 40)).device() << "\n";
  for (const auto& [name, test] : parts) {
    std::mt19937_64 rng(5);
    if (argc == 1 || name == argv[1]) test(rng);
  }
  return report("gpu");
}
