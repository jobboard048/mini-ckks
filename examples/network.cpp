// Runs a 784 -> 64 -> x^2 -> 10 neural network with random weights on an
// encrypted vector, compares the result with plaintext and times each stage.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>

#include "ckks/operators.hpp"

using namespace ckks;

namespace {

std::vector<double> random_vector(std::size_t n, double low, double high, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> d(low, high);
  std::vector<double> v(n);
  for (double& x : v) x = d(rng);
  return v;
}

std::vector<double> plain_linear(const Matrix& m, const std::vector<double>& bias,
                                 const std::vector<double>& x) {
  std::vector<double> y = bias;
  for (std::size_t r = 0; r < m.rows; ++r)
    for (std::size_t c = 0; c < m.cols; ++c) y[r] += m.at(r, c) * x[c];
  return y;
}

// Runs f `repeats` times, prints the shortest time, and returns the last result.
template <class F>
auto timed(const char* name, int repeats, F f) {
  using Clock = std::chrono::steady_clock;
  double best = INFINITY;
  for (int i = 1;; ++i) {
    const auto start = Clock::now();
    auto result = f();
    best = std::min(best, std::chrono::duration<double, std::milli>(Clock::now() - start).count());
    if (i < repeats) continue;
    std::printf("  %-38s %7.1f ms\n", name, best);
    return result;
  }
}

}  // namespace

int main() {
  constexpr int kRepeats = 5;
  std::mt19937_64 rng(1);
  const Matrix w1{64, 784, random_vector(64 * 784, -0.1, 0.1, rng)};
  const Matrix w2{10, 64, random_vector(10 * 64, -0.5, 0.5, rng)};
  const std::vector<double> b1 = random_vector(64, -0.5, 0.5, rng);
  const std::vector<double> b2 = random_vector(10, -0.5, 0.5, rng);
  const std::vector<double> x = random_vector(784, 0, 1, rng);

  const Context ctx(Params{});
  const Encoder encoder(ctx);
  const MatrixPlan plan1 = plan_matrix(ctx, 64, 784), plan2 = plan_matrix(ctx, 10, 64);
  Prng prng;

  std::printf("Client, single thread:\n");
  const SecretKey sk = generate_secret_key(ctx, prng);
  const PublicKey pk = generate_public_key(ctx, sk, prng);
  const KeySwitchKey relin_key = generate_relinearization_key(ctx, sk, prng);
  // The rotations follow from the layer sizes; the weights stay on the server.
  std::vector<int> steps = rotation_steps(plan1);
  for (int s : rotation_steps(plan2)) steps.push_back(s);
  const GaloisKeys keys = timed("generate rotation keys", 1, [&] {
    return generate_galois_keys(ctx, sk, steps, false, prng);
  });
  const Ciphertext input = timed("encode and encrypt the input", kRepeats, [&] {
    return encrypt(ctx, pk, encoder.encode(pack_input(ctx, plan1, x)), prng);
  });

  std::printf("Server, single thread:\n");
  const LinearLayer layer1 = timed("encode the weights (once)", 1, [&] {
    return encode_linear(ctx, encoder, w1, b1, 4);
  });
  const LinearLayer layer2 = encode_linear(ctx, encoder, w2, b2, 2);
  const Ciphertext hidden = timed("linear layer 784 -> 64", kRepeats, [&] {
    return apply_linear(ctx, encoder, layer1, input, keys);
  });
  const Ciphertext activated = timed("activation x^2", kRepeats, [&] {
    return square(ctx, hidden, relin_key);
  });
  const Ciphertext output = timed("linear layer 64 -> 10", kRepeats, [&] {
    return apply_linear(ctx, encoder, layer2, activated, keys);
  });

  std::printf("Effect of hoisting, on the 7 baby steps of the first layer:\n");
  const std::vector<int> baby = {1, 2, 3, 4, 5, 6, 7};
  timed("separate rotations", kRepeats, [&] {
    std::vector<Ciphertext> out;
    for (int k : baby) out.push_back(rotate(ctx, input, k, keys));
    return out;
  });
  timed("hoisted rotations", kRepeats, [&] { return rotate_many(ctx, input, baby, keys); });

  std::vector<double> expected = plain_linear(w1, b1, x);
  for (double& v : expected) v *= v;
  expected = plain_linear(w2, b2, expected);
  const auto result = encoder.decode(decrypt(ctx, sk, output));
  std::printf("%zu rotation keys. Output, encrypted and in plaintext:\n", keys.size());
  for (std::size_t i = 0; i < expected.size(); ++i)
    std::printf("  %+.6f  %+.6f  error %+.1e\n", result[i].real(), expected[i],
                result[i].real() - expected[i]);
}
