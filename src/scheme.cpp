#include "ckks/scheme.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace ckks {

namespace {

void check_same_scale(double a, double b) {
  // Scales that went through the same operations are identical. Anything above
  // rounding error would silently distort the result, so refuse it.
  if (std::abs(a - b) > 1e-12 * std::max(a, b))
    throw std::invalid_argument("CKKS: operands have different scales");
}

void check_scale_fits(const Context& ctx, double scale, std::size_t limbs) {
  if (std::log2(scale) >= ctx.log2_q(limbs))
    throw std::invalid_argument("CKKS: the scale exceeds the modulus; rescale first");
}

i64 to_integer(double value) {
  if (!(std::abs(value) < 0x1p62)) throw std::invalid_argument("CKKS: constant is too large");
  return std::llround(value);
}

}  // namespace

SecretKey generate_secret_key(const Context& ctx, Prng& prng) {
  return {from_signed_ntt(ctx, sample_ternary(ctx.n(), prng), ctx.total_limbs())};
}

PublicKey generate_public_key(const Context& ctx, const SecretKey& sk, Prng& prng) {
  PublicKey pk;
  pk.a = sample_uniform(ctx, ctx.max_limbs(), prng);
  pk.b = from_signed_ntt(ctx, sample_error(ctx.n(), prng), ctx.max_limbs());
  RnsPoly as = pk.a;
  mul_inplace(ctx, as, first_limbs(sk.s, ctx.max_limbs()));
  sub_inplace(ctx, pk.b, as);
  return pk;
}

Ciphertext encrypt(const Context& ctx, const PublicKey& pk, const Plaintext& pt, Prng& prng) {
  const std::size_t limbs = pt.poly.limbs();
  const RnsPoly v = from_signed_ntt(ctx, sample_ternary(ctx.n(), prng), limbs);

  Ciphertext ct;
  ct.scale = pt.scale;
  for (const RnsPoly* key : {&pk.b, &pk.a}) {
    RnsPoly c = from_signed_ntt(ctx, sample_error(ctx.n(), prng), limbs);
    mul_add_inplace(ctx, c, first_limbs(*key, limbs), v);
    ct.parts.push_back(std::move(c));
  }
  add_inplace(ctx, ct.parts[0], pt.poly);
  return ct;
}

Plaintext decrypt(const Context& ctx, const SecretKey& sk, const Ciphertext& ct) {
  const RnsPoly s = first_limbs(sk.s, ct.limbs());
  // Horner's rule in s.
  RnsPoly m = ct.parts.back();
  for (std::size_t i = ct.parts.size() - 1; i-- > 0;) {
    mul_inplace(ctx, m, s);
    add_inplace(ctx, m, ct.parts[i]);
  }
  return {std::move(m), ct.scale};
}

Ciphertext add(const Context& ctx, const Ciphertext& a, const Ciphertext& b) {
  if (a.parts.size() < b.parts.size()) return add(ctx, b, a);
  check_same_scale(a.scale, b.scale);
  Ciphertext out = a;
  for (std::size_t i = 0; i < b.parts.size(); ++i) add_inplace(ctx, out.parts[i], b.parts[i]);
  return out;
}

Ciphertext sub(const Context& ctx, const Ciphertext& a, const Ciphertext& b) {
  check_same_scale(a.scale, b.scale);
  Ciphertext out = a;
  while (out.parts.size() < b.parts.size())
    out.parts.emplace_back(ctx.n(), a.limbs(), /*ntt_form=*/true);
  for (std::size_t i = 0; i < b.parts.size(); ++i) sub_inplace(ctx, out.parts[i], b.parts[i]);
  return out;
}

Ciphertext add_plain(const Context& ctx, const Ciphertext& a, const Plaintext& b) {
  check_same_scale(a.scale, b.scale);
  Ciphertext out = a;
  add_inplace(ctx, out.parts[0], b.poly);
  return out;
}

Ciphertext multiply(const Context& ctx, const Ciphertext& a, const Ciphertext& b) {
  Ciphertext out;
  out.scale = a.scale * b.scale;
  check_scale_fits(ctx, out.scale, a.limbs());
  out.parts.assign(a.parts.size() + b.parts.size() - 1,
                   RnsPoly(ctx.n(), a.limbs(), /*ntt_form=*/true));
  for (std::size_t i = 0; i < a.parts.size(); ++i)
    for (std::size_t j = 0; j < b.parts.size(); ++j)
      mul_add_inplace(ctx, out.parts[i + j], a.parts[i], b.parts[j]);
  return out;
}

Ciphertext multiply_plain(const Context& ctx, const Ciphertext& a, const Plaintext& b) {
  Ciphertext out = a;
  out.scale = a.scale * b.scale;
  check_scale_fits(ctx, out.scale, a.limbs());
  for (RnsPoly& part : out.parts) mul_inplace(ctx, part, b.poly);
  return out;
}

Ciphertext add_constant(const Context& ctx, const Ciphertext& a, double value) {
  const i64 integer = to_integer(value * a.scale);
  Ciphertext out = a;
  // A constant polynomial takes the same value at every root of unity.
  for (std::size_t i = 0; i < a.limbs(); ++i) {
    const Modulus& q = ctx.modulus(i);
    const u64 c = q.from_signed(integer);
    u64* x = out.parts[0].limb(i);
    for (std::size_t j = 0; j < ctx.n(); ++j) x[j] = q.add(x[j], c);
  }
  return out;
}

Ciphertext multiply_constant(const Context& ctx, const Ciphertext& a, double value, double scale) {
  const i64 integer = to_integer(value * scale);
  Ciphertext out = a;
  out.scale = a.scale * scale;
  check_scale_fits(ctx, out.scale, a.limbs());
  for (RnsPoly& part : out.parts)
    for (std::size_t i = 0; i < a.limbs(); ++i) {
      const Modulus& q = ctx.modulus(i);
      const ShoupConstant c(q.from_signed(integer), q);
      u64* x = part.limb(i);
      for (std::size_t j = 0; j < ctx.n(); ++j) x[j] = c.mul(x[j], q.value());
    }
  return out;
}

Ciphertext rescale(const Context& ctx, const Ciphertext& a) {
  Ciphertext out = a;
  for (RnsPoly& part : out.parts) divide_by_last_prime(ctx, part);
  out.scale = a.scale / static_cast<double>(ctx.modulus(a.limbs() - 1).value());
  return out;
}

Ciphertext drop_to_limbs(const Ciphertext& a, std::size_t limbs) {
  Ciphertext out = a;
  for (RnsPoly& part : out.parts) part.keep_limbs(limbs);
  return out;
}

}  // namespace ckks
