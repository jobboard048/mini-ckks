// Arithmetic modulo word-sized primes, plus NTT-friendly prime generation.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

// Marks functions that GPU code calls too. Other compilers than nvcc ignore it.
#ifdef __CUDACC__
#define CKKS_HD __host__ __device__
#else
#define CKKS_HD
#endif

namespace ckks {

using u64 = std::uint64_t;
using i64 = std::int64_t;
__extension__ typedef unsigned __int128 u128;

// An odd modulus q < 2^62 with its precomputed Barrett constant.
//
// The 2^62 bound is what lets the NTT keep values in [0, 4q) between
// butterflies without overflowing 64 bits.
class Modulus {
 public:
  Modulus() = default;
  explicit Modulus(u64 q) : q_(q) {
    if (q < 3 || (q & 1) == 0 || (q >> 62) != 0)
      throw std::invalid_argument("Modulus: q must be odd and in [3, 2^62)");
    // floor(2^128 / q). Equal to floor((2^128 - 1) / q) because q is odd.
    const u128 ratio = ~u128{0} / q;
    ratio_lo_ = static_cast<u64>(ratio);
    ratio_hi_ = static_cast<u64>(ratio >> 64);
  }

  CKKS_HD u64 value() const { return q_; }

  // add, sub and neg expect inputs already in [0, q).
  CKKS_HD u64 add(u64 a, u64 b) const {
    const u64 s = a + b;
    return s >= q_ ? s - q_ : s;
  }
  CKKS_HD u64 sub(u64 a, u64 b) const { return a >= b ? a - b : a + q_ - b; }
  CKKS_HD u64 neg(u64 a) const { return a == 0 ? 0 : q_ - a; }

  // Barrett reduction of any 128-bit value.
  // The estimated quotient is floor(x/q) or one less, so a single conditional
  // subtraction is enough.
  CKKS_HD u64 reduce(u128 x) const {
    const u64 x0 = static_cast<u64>(x);
    const u64 x1 = static_cast<u64>(x >> 64);
    const u128 lo_hi = u128{x0} * ratio_hi_;
    const u128 hi_lo = u128{x1} * ratio_lo_;
    const u128 mid = ((u128{x0} * ratio_lo_) >> 64) + static_cast<u64>(lo_hi) +
                     static_cast<u64>(hi_lo);
    // Only the low 64 bits of the quotient matter: the remainder is below 2q.
    const u64 quotient = x1 * ratio_hi_ + static_cast<u64>(lo_hi >> 64) +
                         static_cast<u64>(hi_lo >> 64) + static_cast<u64>(mid >> 64);
    const u64 r = x0 - quotient * q_;
    return r >= q_ ? r - q_ : r;
  }

  CKKS_HD u64 mul(u64 a, u64 b) const { return reduce(u128{a} * b); }

  u64 pow(u64 base, u64 exp) const {
    u64 result = 1;
    base = reduce(base);
    for (; exp != 0; exp >>= 1) {
      if (exp & 1) result = mul(result, base);
      base = mul(base, base);
    }
    return result;
  }

  // Inverse by Fermat's little theorem, so q must be prime.
  u64 inv(u64 a) const {
    a = reduce(a);
    if (a == 0) throw std::invalid_argument("Modulus::inv: zero has no inverse");
    return pow(a, q_ - 2);
  }

  // Maps a signed integer to its representative in [0, q).
  u64 from_signed(i64 v) const {
    const u64 magnitude = v < 0 ? u64{0} - static_cast<u64>(v) : static_cast<u64>(v);
    const u64 r = reduce(magnitude);
    return v < 0 ? neg(r) : r;
  }

 private:
  u64 q_ = 0;
  u64 ratio_lo_ = 0;
  u64 ratio_hi_ = 0;
};

// Multiplication by a constant w known in advance (Shoup's trick): one high
// product and two low products, with no 128-bit reduction. The alignment lets a
// GPU read both words at once.
struct alignas(16) ShoupConstant {
  u64 w = 0;
  u64 w_shoup = 0;  // floor(w * 2^64 / q)

  ShoupConstant() = default;
  ShoupConstant(u64 value, const Modulus& q)
      : w(value), w_shoup(static_cast<u64>((u128{value} << 64) / q.value())) {}

  // Returns x*w mod q in [0, 2q), for any 64-bit x.
  CKKS_HD u64 mul_lazy(u64 x, u64 q) const {
    const u64 quotient = static_cast<u64>((u128{x} * w_shoup) >> 64);
    return x * w - quotient * q;
  }
  CKKS_HD u64 mul(u64 x, u64 q) const {
    const u64 r = mul_lazy(x, q);
    return r >= q ? r - q : r;
  }
};

// A sum of products modulo q. Reducing is the expensive part, so it is delayed:
// products are below 2^124, so 15 of them and a remainder fit in 128 bits.
class SumOfProducts {
 public:
  CKKS_HD void add(u64 a, u64 b, const Modulus& q) {
    sum_ += u128{a} * b;
    if (++pending_ == 15) {
      sum_ = q.reduce(sum_);
      pending_ = 0;
    }
  }
  CKKS_HD u64 value(const Modulus& q) const { return q.reduce(sum_); }

 private:
  u128 sum_ = 0;
  int pending_ = 0;
};

// Deterministic for every 64-bit input.
bool is_prime(u64 n);

// Returns `count` distinct primes q = 1 (mod 2^(log_n+1)), the ones closest to
// 2^bits that are not in `exclude`. Staying close to 2^bits keeps the scale
// nearly constant across rescalings.
std::vector<u64> generate_ntt_primes(int bits, int log_n, std::size_t count,
                                     const std::vector<u64>& exclude = {});

// Returns an element of order exactly 2^(log_n+1) modulo the prime q.
u64 find_primitive_root(const Modulus& q, int log_n);

}  // namespace ckks
