#include "ckks/encoder.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace ckks {

using Complex = std::complex<double>;

Encoder::Encoder(const Context& ctx) : ctx_(ctx) {
  const std::size_t m = 2 * ctx.n();
  powers_of_5_.resize(ctx.slots());
  std::size_t p = 1;
  for (auto& v : powers_of_5_) {
    v = p;
    p = p * 5 % m;
  }
  zeta_powers_.resize(m);
  for (std::size_t k = 0; k < m; ++k)
    zeta_powers_[k] = std::polar(1.0, 2.0 * std::numbers::pi * static_cast<double>(k) /
                                          static_cast<double>(m));
}

namespace {

void bit_reverse_permute(std::vector<Complex>& v) {
  int bits = 0;
  while ((std::size_t{1} << bits) < v.size()) ++bits;
  for (std::size_t i = 0; i < v.size(); ++i) {
    const std::size_t r = bit_reverse(i, bits);
    if (i < r) std::swap(v[i], v[r]);
  }
}

}  // namespace

// zeta^(5^j * N/2) = i for every j, so a real polynomial of degree < N folds
// into the complex polynomial with coefficients m_k + i*m_(k+N/2). Evaluating
// it at the N/2 points zeta^(5^j) is then an FFT of size N/2 whose twiddle
// factors follow the powers of 5.
void Encoder::embed(std::vector<Complex>& v) const {
  const std::size_t size = v.size();
  const std::size_t m = zeta_powers_.size();
  bit_reverse_permute(v);
  for (std::size_t len = 2; len <= size; len *= 2) {
    const std::size_t half = len / 2, period = 4 * len, stride = m / period;
    for (std::size_t start = 0; start < size; start += len) {
      for (std::size_t j = 0; j < half; ++j) {
        const Complex w = zeta_powers_[(powers_of_5_[j] % period) * stride];
        const Complex a = v[start + j];
        const Complex b = v[start + j + half] * w;
        v[start + j] = a + b;
        v[start + j + half] = a - b;
      }
    }
  }
}

void Encoder::embed_inverse(std::vector<Complex>& v) const {
  const std::size_t size = v.size();
  const std::size_t m = zeta_powers_.size();
  for (std::size_t len = size; len >= 2; len /= 2) {
    const std::size_t half = len / 2, period = 4 * len, stride = m / period;
    for (std::size_t start = 0; start < size; start += len) {
      for (std::size_t j = 0; j < half; ++j) {
        const Complex w = std::conj(zeta_powers_[(powers_of_5_[j] % period) * stride]);
        const Complex a = v[start + j];
        const Complex b = v[start + j + half];
        v[start + j] = a + b;
        v[start + j + half] = (a - b) * w;
      }
    }
  }
  bit_reverse_permute(v);
  for (Complex& x : v) x /= static_cast<double>(size);
}

Plaintext Encoder::encode(const std::vector<Complex>& values, double scale,
                          std::size_t limbs) const {
  const std::size_t slots = ctx_.slots();
  if (limbs == 0) limbs = ctx_.max_limbs();
  if (limbs > ctx_.max_limbs()) throw std::invalid_argument("encode: too many limbs");
  if (values.size() > slots) throw std::invalid_argument("encode: more values than slots");
  if (!(scale > 0) || !std::isfinite(scale)) throw std::invalid_argument("encode: bad scale");

  std::vector<Complex> v(values);
  v.resize(slots);
  embed_inverse(v);

  // Coefficients must fit in a signed 64-bit integer and in (-Q/2, Q/2).
  const double limit = std::exp2(std::min(62.0, ctx_.log2_q(limbs) - 1));
  std::vector<i64> coeffs(ctx_.n());
  for (std::size_t j = 0; j < slots; ++j) {
    const double re = v[j].real() * scale, im = v[j].imag() * scale;
    if (!(std::abs(re) < limit && std::abs(im) < limit))
      throw std::invalid_argument("encode: values times scale are too large for the modulus");
    coeffs[j] = std::llround(re);
    coeffs[j + slots] = std::llround(im);
  }

  Plaintext pt{from_signed(ctx_, coeffs, limbs), scale};
  to_ntt(ctx_, pt.poly);
  return pt;
}

std::vector<Complex> Encoder::decode(const Plaintext& pt) const {
  RnsPoly p = pt.poly;
  if (p.ntt_form()) from_ntt(ctx_, p);
  const std::vector<double> coeffs = to_centered_doubles(ctx_, p);
  const std::size_t slots = ctx_.slots();
  std::vector<Complex> v(slots);
  for (std::size_t j = 0; j < slots; ++j)
    v[j] = Complex(coeffs[j], coeffs[j + slots]) / pt.scale;
  embed(v);
  return v;
}

std::vector<double> to_centered_doubles(const Context& ctx, const RnsPoly& p) {
  if (p.ntt_form()) throw std::invalid_argument("to_centered_doubles: expects coefficient form");
  const std::size_t limbs = p.limbs();

  // inv[i][k] = q_k^-1 mod q_i, for k < i.
  std::vector<std::vector<u64>> inv(limbs);
  std::vector<double> radix(limbs, 1.0);  // q_0 * ... * q_(i-1)
  for (std::size_t i = 0; i < limbs; ++i) {
    for (std::size_t k = 0; k < i; ++k)
      inv[i].push_back(ctx.modulus(i).inv(ctx.modulus(k).value()));
    if (i > 0) radix[i] = radix[i - 1] * static_cast<double>(ctx.modulus(i - 1).value());
  }

  // Garner's algorithm: digits d with x = d_0 + d_1*q_0 + d_2*q_0*q_1 + ...
  auto to_mixed_radix = [&](std::vector<u64>& d) {
    for (std::size_t i = 1; i < limbs; ++i) {
      const Modulus& q = ctx.modulus(i);
      for (std::size_t k = 0; k < i; ++k)
        d[i] = q.mul(q.sub(d[i], q.reduce(d[k])), inv[i][k]);
    }
  };

  std::vector<double> out(p.n());
  std::vector<u64> pos(limbs), neg(limbs);
  for (std::size_t j = 0; j < p.n(); ++j) {
    for (std::size_t i = 0; i < limbs; ++i) {
      pos[i] = p.limb(i)[j];
      neg[i] = ctx.modulus(i).neg(pos[i]);
    }
    to_mixed_radix(pos);
    to_mixed_radix(neg);
    // The representatives of x and -x add up to Q, so the smaller one is |x|.
    // Comparing digits from the top keeps this exact, and converting only the
    // smaller one keeps full double precision for small negative values.
    const bool negative =
        std::lexicographical_compare(neg.rbegin(), neg.rend(), pos.rbegin(), pos.rend());
    const std::vector<u64>& d = negative ? neg : pos;
    double magnitude = 0;
    for (std::size_t i = limbs; i-- > 0;) magnitude += static_cast<double>(d[i]) * radix[i];
    out[j] = negative ? -magnitude : magnitude;
  }
  return out;
}

}  // namespace ckks
