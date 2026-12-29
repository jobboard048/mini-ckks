// Helpers for vectors of slot values.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <functional>
#include <random>
#include <vector>

using Complex = std::complex<double>;
using Slots = std::vector<Complex>;

inline Slots random_slots(std::size_t count, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> d(-1, 1);
  Slots v(count);
  for (Complex& x : v) x = {d(rng), d(rng)};
  return v;
}

inline Slots zip(const Slots& a, const Slots& b,
                 const std::function<Complex(Complex, Complex)>& f) {
  Slots out(a.size());
  for (std::size_t i = 0; i < a.size(); ++i) out[i] = f(a[i], b.at(i));
  return out;
}

inline Slots rotated_left(Slots v, std::size_t steps) {
  std::rotate(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(steps), v.end());
  return v;
}

inline double max_error(const Slots& a, const Slots& b) {
  if (a.size() != b.size()) return INFINITY;
  double e = 0;
  for (std::size_t i = 0; i < a.size(); ++i) e = std::max(e, std::abs(a[i] - b[i]));
  return e;
}

inline double rms_error(const Slots& a, const Slots& b) {
  if (a.size() != b.size()) return INFINITY;
  double sum = 0;
  for (std::size_t i = 0; i < a.size(); ++i) sum += std::norm(a[i] - b[i]);
  return std::sqrt(sum / static_cast<double>(a.size()));
}
