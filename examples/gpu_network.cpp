// Times the same operations on the CPU, single thread, and on the GPU: a batch
// of NTTs, a rotation, then the layers of a 784 -> 64 -> x^2 -> 10 network.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>

#include "ckks/gpu.hpp"

using namespace ckks;

namespace {

std::vector<double> random_vector(std::size_t n, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> d(-0.1, 0.1);
  std::vector<double> v(n);
  for (double& x : v) x = d(rng);
  return v;
}

// The shortest of 5 to 50 runs, in milliseconds. The first 0.3 seconds are not
// counted, because the GPU needs a moment to reach its full speed.
template <class F>
double best_time(F f) {
  using Clock = std::chrono::steady_clock;
  const auto elapsed = [](Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  };
  const auto begin = Clock::now();
  do f();
  while (elapsed(begin) < 300);

  double best = INFINITY, total = 0;
  for (int i = 0; i < 5 || (i < 50 && total < 1000); ++i) {
    const auto start = Clock::now();
    f();
    const double ms = elapsed(start);
    best = std::min(best, ms);
    total += ms;
  }
  return best;
}

}  // namespace

int main() {
  const Context ctx(Params{});
  const gpu::Engine engine(ctx);
  const Encoder encoder(ctx);
  std::mt19937_64 rng(1);
  Prng prng;

  std::vector<int> steps = rotation_steps(plan_matrix(ctx, 64, 784));
  for (int s : rotation_steps(plan_matrix(ctx, 10, 64))) steps.push_back(s);
  const SecretKey sk = generate_secret_key(ctx, prng);
  const PublicKey pk = generate_public_key(ctx, sk, prng);
  const KeySwitchKey relin_key = generate_relinearization_key(ctx, sk, prng);
  const GaloisKeys keys = generate_galois_keys(ctx, sk, steps, false, prng);
  const Matrix weights1{64, 784, random_vector(64 * 784, rng)};
  const Matrix weights2{10, 64, random_vector(10 * 64, rng)};
  const LinearLayer layer1 = encode_linear(ctx, encoder, weights1, random_vector(64, rng), 4);
  const LinearLayer layer2 = encode_linear(ctx, encoder, weights2, random_vector(10, rng), 2);

  const gpu::SwitchKey gpu_relin_key = engine.upload(relin_key);
  const gpu::GaloisKeys gpu_keys = engine.upload(keys);
  gpu::LinearLayer gpu_layer1 = engine.upload(layer1), gpu_layer2 = engine.upload(layer2);

  std::printf("GPU: %s. N = %zu\n%-30s %10s %10s %8s\n", engine.device().c_str(), ctx.n(), "",
              "CPU", "GPU", "ratio");
  const auto compare = [&](const char* name, auto cpu, auto gpu) {
    const double cpu_ms = best_time(cpu);
    const double gpu_ms = best_time([&] {
      gpu();
      engine.wait();
    });
    std::printf("%-30s %7.2f ms %7.3f ms %7.1fx\n", name, cpu_ms, gpu_ms, cpu_ms / gpu_ms);
    std::fflush(stdout);
  };

  // 16 parts of 4 limbs: 64 transforms at once.
  Ciphertext many;
  many.parts.assign(16, RnsPoly(ctx.n(), 4, /*ntt_form=*/false));
  for (RnsPoly& p : many.parts)
    for (std::size_t i = 0; i < 4; ++i)
      for (std::size_t j = 0; j < ctx.n(); ++j) p.limb(i)[j] = rng() % ctx.modulus(i).value();
  const gpu::Ciphertext gpu_many = engine.upload(many);
  compare(
      "64 NTTs",
      [&] {
        Ciphertext copy = many;
        for (RnsPoly& p : copy.parts) to_ntt(ctx, p);
      },
      [&] { engine.to_ntt(gpu_many); });

  const Ciphertext x = encrypt(ctx, pk, encoder.encode({0.5, 0.25}), prng);
  const gpu::Ciphertext gx = engine.upload(x);
  compare("rotation", [&] { rotate(ctx, x, 1, keys); }, [&] { engine.rotate(gx, 1, gpu_keys); });

  const Ciphertext hidden = apply_linear(ctx, encoder, layer1, x, keys);
  const gpu::Ciphertext gpu_hidden = engine.apply_linear(gpu_layer1, gx, gpu_keys);
  compare(
      "linear layer 784 -> 64", [&] { apply_linear(ctx, encoder, layer1, x, keys); },
      [&] { engine.apply_linear(gpu_layer1, gx, gpu_keys); });

  const Ciphertext activated = square(ctx, hidden, relin_key);
  const gpu::Ciphertext gpu_activated = engine.square(gpu_hidden, gpu_relin_key);
  compare(
      "activation x^2", [&] { square(ctx, hidden, relin_key); },
      [&] { engine.square(gpu_hidden, gpu_relin_key); });

  compare(
      "linear layer 64 -> 10", [&] { apply_linear(ctx, encoder, layer2, activated, keys); },
      [&] { engine.apply_linear(gpu_layer2, gpu_activated, gpu_keys); });

  const Ciphertext expected = apply_linear(ctx, encoder, layer2, activated, keys);
  Ciphertext output;
  compare(
      "whole network, with transfers",
      [&] {
        const Ciphertext y = square(ctx, apply_linear(ctx, encoder, layer1, x, keys), relin_key);
        apply_linear(ctx, encoder, layer2, y, keys);
      },
      [&] {
        const gpu::Ciphertext h = engine.apply_linear(gpu_layer1, engine.upload(x), gpu_keys);
        const gpu::Ciphertext y = engine.square(h, gpu_relin_key);
        output = engine.download(engine.apply_linear(gpu_layer2, y, gpu_keys));
      });

  const bool same = output.parts == expected.parts;
  std::printf("CPU and GPU outputs are %s\n", same ? "identical" : "DIFFERENT");
  return same ? 0 : 1;
}
