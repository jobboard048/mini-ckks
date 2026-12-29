#include "ckks/poly.hpp"

#include <utility>

namespace ckks {

namespace {

void check_same_shape(const RnsPoly& a, const RnsPoly& b) {
  if (a.n() != b.n() || a.limbs() != b.limbs())
    throw std::invalid_argument("RnsPoly: operands have different sizes");
  if (a.ntt_form() != b.ntt_form())
    throw std::invalid_argument("RnsPoly: one operand is in NTT form, the other is not");
}

void check_ntt_form(const RnsPoly& p) {
  if (!p.ntt_form()) throw std::invalid_argument("RnsPoly: operand must be in NTT form");
}

}  // namespace

void RnsPoly::keep_limbs(std::size_t limbs) {
  if (limbs == 0 || limbs > limbs_)
    throw std::invalid_argument("RnsPoly::keep_limbs: invalid number of limbs");
  data_.resize(limbs * n_);
  limbs_ = limbs;
}

RnsPoly from_signed(const Context& ctx, const std::vector<i64>& coeffs, std::size_t limbs) {
  if (coeffs.size() != ctx.n()) throw std::invalid_argument("from_signed: expected N coefficients");
  if (limbs == 0 || limbs > ctx.total_limbs())
    throw std::invalid_argument("from_signed: invalid number of limbs");
  RnsPoly p(ctx.n(), limbs, /*ntt_form=*/false);
  for (std::size_t i = 0; i < limbs; ++i) {
    const Modulus& q = ctx.modulus(i);
    u64* out = p.limb(i);
    for (std::size_t j = 0; j < ctx.n(); ++j) out[j] = q.from_signed(coeffs[j]);
  }
  return p;
}

RnsPoly from_signed_ntt(const Context& ctx, const std::vector<i64>& coeffs, std::size_t limbs) {
  RnsPoly p = from_signed(ctx, coeffs, limbs);
  to_ntt(ctx, p);
  return p;
}

RnsPoly first_limbs(const RnsPoly& p, std::size_t limbs) {
  RnsPoly out = p;
  out.keep_limbs(limbs);
  return out;
}

void to_ntt(const Context& ctx, RnsPoly& p) {
  if (p.ntt_form()) throw std::invalid_argument("to_ntt: already in NTT form");
  for (std::size_t i = 0; i < p.limbs(); ++i) ctx.ntt(i).forward(p.limb(i));
  p.set_ntt_form(true);
}

void from_ntt(const Context& ctx, RnsPoly& p) {
  check_ntt_form(p);
  for (std::size_t i = 0; i < p.limbs(); ++i) ctx.ntt(i).inverse(p.limb(i));
  p.set_ntt_form(false);
}

void add_inplace(const Context& ctx, RnsPoly& a, const RnsPoly& b) {
  check_same_shape(a, b);
  for (std::size_t i = 0; i < a.limbs(); ++i) {
    const Modulus& q = ctx.modulus(i);
    u64* x = a.limb(i);
    const u64* y = b.limb(i);
    for (std::size_t j = 0; j < a.n(); ++j) x[j] = q.add(x[j], y[j]);
  }
}

void sub_inplace(const Context& ctx, RnsPoly& a, const RnsPoly& b) {
  check_same_shape(a, b);
  for (std::size_t i = 0; i < a.limbs(); ++i) {
    const Modulus& q = ctx.modulus(i);
    u64* x = a.limb(i);
    const u64* y = b.limb(i);
    for (std::size_t j = 0; j < a.n(); ++j) x[j] = q.sub(x[j], y[j]);
  }
}

void mul_inplace(const Context& ctx, RnsPoly& a, const RnsPoly& b) {
  check_same_shape(a, b);
  check_ntt_form(a);
  for (std::size_t i = 0; i < a.limbs(); ++i) {
    const Modulus& q = ctx.modulus(i);
    u64* x = a.limb(i);
    const u64* y = b.limb(i);
    for (std::size_t j = 0; j < a.n(); ++j) x[j] = q.mul(x[j], y[j]);
  }
}

void mul_add_inplace(const Context& ctx, RnsPoly& acc, const RnsPoly& a, const RnsPoly& b) {
  check_same_shape(a, b);
  check_same_shape(acc, a);
  check_ntt_form(a);
  for (std::size_t i = 0; i < a.limbs(); ++i) {
    const Modulus& q = ctx.modulus(i);
    u64* out = acc.limb(i);
    const u64* x = a.limb(i);
    const u64* y = b.limb(i);
    // x*y + out < 2^124 + 2^62, so one reduction covers both operations.
    for (std::size_t j = 0; j < a.n(); ++j) out[j] = q.reduce(u128{x[j]} * y[j] + out[j]);
  }
}

void convert_centered(const Context& ctx, std::size_t from, const u64* in, std::size_t to,
                      u64* out) {
  const Modulus& p = ctx.modulus(from);
  const Modulus& q = ctx.modulus(to);
  // Adding p/2 before the change of modulus and subtracting it after moves the
  // range from [0, p) to [-p/2, p/2] without a branch.
  const u64 half = p.value() / 2, half_mod_q = q.reduce(half);
  for (std::size_t j = 0; j < ctx.n(); ++j)
    out[j] = q.sub(q.reduce(p.add(in[j], half)), half_mod_q);
  ctx.ntt(to).forward(out);
}

void divide_by_prime(const Context& ctx, RnsPoly& p, std::size_t dropped,
                     std::vector<u64> residues) {
  check_ntt_form(p);
  if (residues.size() != p.n()) throw std::invalid_argument("divide_by_prime: wrong size");
  const u64 divisor = ctx.modulus(dropped).value();

  // Let x be the value and r its centered remainder modulo the divisor. Then
  // (x - r) / divisor is an exact division and equals x / divisor rounded to
  // nearest.
  ctx.ntt(dropped).inverse(residues.data());
  std::vector<u64> r(p.n());
  for (std::size_t i = 0; i < p.limbs(); ++i) {
    const Modulus& q = ctx.modulus(i);
    convert_centered(ctx, dropped, residues.data(), i, r.data());
    const ShoupConstant inv(q.inv(divisor), q);
    u64* x = p.limb(i);
    for (std::size_t j = 0; j < p.n(); ++j) x[j] = inv.mul(q.sub(x[j], r[j]), q.value());
  }
}

void divide_by_last_prime(const Context& ctx, RnsPoly& p) {
  if (p.limbs() < 2) throw std::invalid_argument("divide_by_last_prime: only one limb left");
  const std::size_t last = p.limbs() - 1;
  std::vector<u64> residues(p.limb(last), p.limb(last) + p.n());
  p.keep_limbs(last);
  divide_by_prime(ctx, p, last, std::move(residues));
}

RnsPoly automorphism(const Context& ctx, const RnsPoly& p, u64 g) {
  check_ntt_form(p);
  if ((g & 1) == 0) throw std::invalid_argument("automorphism: g must be odd");
  // Entry i of the NTT is p(psi^e) with e = 2*bit_reverse(i) + 1. Applying
  // X -> X^g turns it into p(psi^(g*e)), which is another entry of the NTT: the
  // automorphism is the same permutation for every prime.
  const std::size_t n = p.n(), mask = 2 * n - 1;
  std::vector<std::size_t> source(n);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t e = (g * (2 * bit_reverse(i, ctx.log_n()) + 1)) & mask;
    source[i] = bit_reverse(e / 2, ctx.log_n());
  }
  RnsPoly out(n, p.limbs(), /*ntt_form=*/true);
  for (std::size_t k = 0; k < p.limbs(); ++k)
    for (std::size_t i = 0; i < n; ++i) out.limb(k)[i] = p.limb(k)[source[i]];
  return out;
}

}  // namespace ckks
