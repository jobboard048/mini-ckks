// What the benchmarks compute and how they time it. Every library does the same
// work: the layers of an encrypted 784 -> 64 -> x^2 -> 10 network, and the
// operations that these layers are made of.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "ckks/operators.hpp"

namespace bench {

inline constexpr int kScaleBits = 40;
// With a first prime of 50 bits, OpenFHE chooses the same shape of keys as
// mini-ckks: one digit per prime and a single special prime.
inline constexpr int kFirstPrimeBits = 50;

inline std::vector<double> random_vector(std::size_t n, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> d(-0.1, 0.1);
  std::vector<double> v(n);
  for (double& x : v) x = d(rng);
  return v;
}

struct Workload {
  std::mt19937_64 rng{1};
  int log_n, depth;
  ckks::Matrix weights1{64, 784, random_vector(64 * 784, rng)};
  ckks::Matrix weights2{10, 64, random_vector(10 * 64, rng)};
  std::vector<double> bias1 = random_vector(64, rng), bias2 = random_vector(10, rng);
  std::vector<double> input = random_vector(784, rng);

  // Arguments of every benchmark: [log2(N)] [multiplications allowed, at least 3]
  Workload(int argc, char** argv)
      : log_n(argc > 1 ? std::atoi(argv[1]) : 14), depth(argc > 2 ? std::atoi(argv[2]) : 3) {}

  ckks::Params params() const {
    ckks::Params p;
    p.log_n = log_n;
    p.log_scale = kScaleBits;
    p.prime_bits.assign(static_cast<std::size_t>(depth) + 1, kScaleBits);
    p.prime_bits[0] = kFirstPrimeBits;
    p.special_prime_bits = 60;
    return p;
  }

  // The rotations that both layers use.
  std::vector<int> steps(const ckks::Context& ctx) const {
    std::vector<int> all = ckks::rotation_steps(ckks::plan_matrix(ctx, 64, 784));
    for (int s : ckks::rotation_steps(ckks::plan_matrix(ctx, 10, 64)))
      if (std::find(all.begin(), all.end(), s) == all.end()) all.push_back(s);
    return all;
  }

  // The output of the network, computed without encryption.
  std::vector<double> expected() const {
    std::vector<double> hidden = multiply(weights1, input, bias1);
    for (double& v : hidden) v *= v;
    return multiply(weights2, hidden, bias2);
  }

 private:
  static std::vector<double> multiply(const ckks::Matrix& m, const std::vector<double>& x,
                                      std::vector<double> y) {
    for (std::size_t r = 0; r < m.rows; ++r)
      for (std::size_t c = 0; c < m.cols; ++c) y[r] += m.at(r, c) * x[c];
    return y;
  }
};

// Prints the parameters that decide the cost, to check that they are the same
// for every library.
inline void print_keys(std::size_t n, std::size_t primes, std::size_t digits,
                       std::size_t special_primes, double log2_qp) {
  std::printf("# N = %zu, %zu primes in %zu digits, %zu special, log2(QP) = %.0f\n", n, primes,
              digits, special_primes, log2_qp);
}

// Prints the median time of an operation, in milliseconds. It must include
// waiting for the GPU, if there is one. The first runs are not counted: libraries
// allocate memory then, and the GPU needs a moment to reach its full speed.
template <class F>
void time(const char* name, F operation) {
  using Clock = std::chrono::steady_clock;
  const auto elapsed = [](Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  };
  const auto begin = Clock::now();
  do operation();
  while (elapsed(begin) < 300);

  std::vector<double> runs;
  double total = 0;
  while (runs.size() < 5 || (runs.size() < 500 && total < 1000)) {
    const auto start = Clock::now();
    operation();
    runs.push_back(elapsed(start));
    total += runs.back();
  }
  std::nth_element(runs.begin(), runs.begin() + runs.size() / 2, runs.end());
  std::printf("%s\t%.4f\n", name, runs[runs.size() / 2]);
  std::fflush(stdout);
}

// Fails the benchmark if the encrypted network did not compute the right thing.
inline int check(const std::vector<double>& output, const std::vector<double>& expected) {
  double error = 0;
  for (std::size_t i = 0; i < expected.size(); ++i)
    error = std::max(error, std::abs(output[i] - expected[i]));
  std::printf("# largest error of the network output: %.1e\n", error);
  return error < 1e-4 ? 0 : 1;
}

}  // namespace bench
