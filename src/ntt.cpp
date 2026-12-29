#include "ckks/ntt.hpp"

namespace ckks {

NttTables::NttTables(int log_n, const Modulus& q, u64 psi) : log_n_(log_n), q_(q), psi_(psi) {
  const std::size_t n = std::size_t{1} << log_n;
  if (psi_ == 0) psi_ = find_primitive_root(q, log_n);
  if (q.pow(psi_, n) != q.value() - 1)
    throw std::invalid_argument("NttTables: psi is not a primitive 2N-th root of unity");

  roots_.resize(n);
  inv_roots_.resize(n);
  const u64 inv_psi = q.inv(psi_);
  u64 power = 1, inv_power = 1;
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t r = bit_reverse(i, log_n);
    roots_[r] = ShoupConstant(power, q);
    inv_roots_[r] = ShoupConstant(inv_power, q);
    power = q.mul(power, psi_);
    inv_power = q.mul(inv_power, inv_psi);
  }
  inv_n_ = ShoupConstant(q.inv(n), q);
}

// Cooley-Tukey butterflies with Harvey's lazy reduction: values stay in
// [0, 4q) between stages and are fully reduced once at the end.
void NttTables::forward(u64* a) const {
  const std::size_t n = std::size_t{1} << log_n_;
  const u64 q = q_.value();
  const u64 two_q = 2 * q;

  for (std::size_t m = 1, t = n / 2; m < n; m *= 2, t /= 2) {
    for (std::size_t i = 0; i < m; ++i) {
      const ShoupConstant w = roots_[m + i];
      u64* x = a + 2 * i * t;
      u64* y = x + t;
      for (std::size_t j = 0; j < t; ++j) {
        u64 u = x[j];
        if (u >= two_q) u -= two_q;
        const u64 v = w.mul_lazy(y[j], q);
        x[j] = u + v;
        y[j] = u + two_q - v;
      }
    }
  }
  for (std::size_t j = 0; j < n; ++j) {
    u64 v = a[j];
    if (v >= two_q) v -= two_q;
    if (v >= q) v -= q;
    a[j] = v;
  }
}

// Gentleman-Sande butterflies: values stay in [0, 2q) between stages.
void NttTables::inverse(u64* a) const {
  const std::size_t n = std::size_t{1} << log_n_;
  const u64 q = q_.value();
  const u64 two_q = 2 * q;

  for (std::size_t m = n / 2, t = 1; m >= 1; m /= 2, t *= 2) {
    for (std::size_t i = 0; i < m; ++i) {
      const ShoupConstant w = inv_roots_[m + i];
      u64* x = a + 2 * i * t;
      u64* y = x + t;
      for (std::size_t j = 0; j < t; ++j) {
        const u64 u = x[j];
        const u64 v = y[j];
        const u64 s = u + v;
        x[j] = s >= two_q ? s - two_q : s;
        y[j] = w.mul_lazy(u + two_q - v, q);
      }
    }
  }
  for (std::size_t j = 0; j < n; ++j) a[j] = inv_n_.mul(a[j], q);
}

}  // namespace ckks
