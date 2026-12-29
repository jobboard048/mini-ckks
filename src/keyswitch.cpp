#include "ckks/keyswitch.hpp"

#include <algorithm>
#include <string>

namespace ckks {

namespace {

// Inverse of an odd number modulo 2N, by Newton's iteration: each step doubles
// the number of correct low bits, starting from 3.
u64 inverse_mod_2n(const Context& ctx, u64 g) {
  u64 x = g;
  for (int i = 0; i < 5; ++i) x *= 2 - g * x;
  return x & (2 * ctx.n() - 1);
}

void check_two_parts(const Ciphertext& ct) {
  if (ct.parts.size() != 2)
    throw std::invalid_argument("CKKS: relinearize before rotating or conjugating");
}

// `digits` are those of ct.parts[1].
Ciphertext apply_galois(const Context& ctx, const Ciphertext& ct, const Digits& digits, u64 g,
                        const GaloisKeys& keys) {
  const auto key = keys.find(g);
  if (key == keys.end())
    throw std::invalid_argument("CKKS: no key for the automorphism X -> X^" + std::to_string(g));

  // Switch first, permute after: the key leads from s to s(X^(1/g)), which the
  // automorphism then turns back into s. In this order the digits do not
  // depend on g, so several rotations can share them.
  auto [d0, d1] = switch_key(ctx, digits, key->second);
  add_inplace(ctx, d0, ct.parts[0]);
  return {{automorphism(ctx, d0, g), automorphism(ctx, d1, g)}, ct.scale};
}

}  // namespace

KeySwitchKey generate_key_switch_key(const Context& ctx, const RnsPoly& from, const RnsPoly& to,
                                     Prng& prng) {
  if (!ctx.has_special_prime())
    throw std::invalid_argument("CKKS: key switching needs a context with a special prime");
  const u64 special = ctx.modulus(ctx.max_limbs()).value();

  KeySwitchKey key;
  for (std::size_t j = 0; j < ctx.max_limbs(); ++j) {
    RnsPoly a = sample_uniform(ctx, ctx.total_limbs(), prng);
    RnsPoly b = from_signed_ntt(ctx, sample_error(ctx.n(), prng), ctx.total_limbs());
    RnsPoly as = a;
    mul_inplace(ctx, as, to);
    sub_inplace(ctx, b, as);

    // Add P*T_j*from. It is P*from modulo q_j and zero modulo the other primes.
    const Modulus& q = ctx.modulus(j);
    const ShoupConstant p(q.reduce(special), q);
    for (std::size_t k = 0; k < ctx.n(); ++k)
      b.limb(j)[k] = q.add(b.limb(j)[k], p.mul(from.limb(j)[k], q.value()));

    key.b.push_back(std::move(b));
    key.a.push_back(std::move(a));
  }
  return key;
}

Digits decompose(const Context& ctx, const RnsPoly& c) {
  if (!ctx.has_special_prime() || c.limbs() > ctx.max_limbs())
    throw std::invalid_argument("decompose: the polynomial does not match the context");
  const std::size_t limbs = c.limbs(), special = ctx.max_limbs();

  // Digit j is limb j in coefficient form, read as centered integers.
  // Centering matters: digits in [0, q_j) average q_j/2, and the polynomial
  // q_j/2 * (1 + X + X^2 + ...) is huge at the roots of unity closest to 1. The
  // noise of the slots there, slot 0 first, would be 100 times larger.
  RnsPoly coefficients = c;
  from_ntt(ctx, coefficients);

  Digits digits{limbs, {}};
  for (std::size_t j = 0; j < limbs; ++j) {
    RnsPoly digit(ctx.n(), limbs + 1, /*ntt_form=*/true);
    for (std::size_t t = 0; t <= limbs; ++t) {
      if (t == j)  // modulo q_j itself, the digit is the limb of c
        std::copy_n(c.limb(j), ctx.n(), digit.limb(t));
      else
        convert_centered(ctx, j, coefficients.limb(j), t < limbs ? t : special, digit.limb(t));
    }
    digits.polys.push_back(std::move(digit));
  }
  return digits;
}

std::pair<RnsPoly, RnsPoly> switch_key(const Context& ctx, const Digits& c,
                                       const KeySwitchKey& key) {
  if (key.b.size() != ctx.max_limbs() || key.a.size() != ctx.max_limbs())
    throw std::invalid_argument("switch_key: the key does not match the context");
  const std::size_t n = ctx.n(), special = ctx.max_limbs();

  // For each half of the key: sum of digit_j * key_j, then division by P.
  auto half = [&](const std::vector<RnsPoly>& key_half) {
    RnsPoly sum(n, c.limbs + 1, /*ntt_form=*/true);
    for (std::size_t t = 0; t <= c.limbs; ++t) {
      const std::size_t prime = t < c.limbs ? t : special;
      const Modulus& q = ctx.modulus(prime);
      u64* out = sum.limb(t);
      for (std::size_t j = 0; j < c.limbs; ++j) {
        const u64* digit = c.polys[j].limb(t);
        const u64* k = key_half[j].limb(prime);
        for (std::size_t i = 0; i < n; ++i) out[i] = q.reduce(u128{digit[i]} * k[i] + out[i]);
      }
    }
    std::vector<u64> modulo_p(sum.limb(c.limbs), sum.limb(c.limbs) + n);
    sum.keep_limbs(c.limbs);
    divide_by_prime(ctx, sum, special, std::move(modulo_p));
    return sum;
  };
  return {half(key.b), half(key.a)};
}

std::pair<RnsPoly, RnsPoly> switch_key(const Context& ctx, const RnsPoly& c,
                                       const KeySwitchKey& key) {
  return switch_key(ctx, decompose(ctx, c), key);
}

KeySwitchKey generate_relinearization_key(const Context& ctx, const SecretKey& sk, Prng& prng) {
  RnsPoly s_squared = sk.s;
  mul_inplace(ctx, s_squared, sk.s);
  return generate_key_switch_key(ctx, s_squared, sk.s, prng);
}

Ciphertext relinearize(const Context& ctx, const Ciphertext& ct, const KeySwitchKey& key) {
  if (ct.parts.size() != 3)
    throw std::invalid_argument("relinearize: expects a ciphertext with three parts");
  auto [d0, d1] = switch_key(ctx, ct.parts[2], key);
  add_inplace(ctx, d0, ct.parts[0]);
  add_inplace(ctx, d1, ct.parts[1]);
  return {{std::move(d0), std::move(d1)}, ct.scale};
}

u64 rotation_element(const Context& ctx, int steps) {
  // 5 has order N/2 modulo 2N, so steps only matter modulo the slot count.
  const i64 slots = static_cast<i64>(ctx.slots());
  const i64 power = ((steps % slots) + slots) % slots;
  u64 g = 1;
  for (i64 i = 0; i < power; ++i) g = g * 5 & (2 * ctx.n() - 1);
  return g;
}

u64 conjugation_element(const Context& ctx) { return 2 * ctx.n() - 1; }

GaloisKeys generate_galois_keys(const Context& ctx, const SecretKey& sk,
                                const std::vector<int>& steps, bool conjugation, Prng& prng) {
  std::vector<u64> elements;
  for (int k : steps) elements.push_back(rotation_element(ctx, k));
  if (conjugation) elements.push_back(conjugation_element(ctx));

  GaloisKeys keys;
  for (u64 g : elements)
    if (g != 1 && !keys.contains(g)) {
      const RnsPoly target = automorphism(ctx, sk.s, inverse_mod_2n(ctx, g));
      keys.emplace(g, generate_key_switch_key(ctx, sk.s, target, prng));
    }
  return keys;
}

Ciphertext rotate(const Context& ctx, const Ciphertext& ct, int steps, const GaloisKeys& keys) {
  return rotate_many(ctx, ct, {steps}, keys)[0];
}

std::vector<Ciphertext> rotate_many(const Context& ctx, const Ciphertext& ct,
                                    const std::vector<int>& steps, const GaloisKeys& keys) {
  check_two_parts(ct);
  Digits digits;
  std::vector<Ciphertext> out;
  for (int k : steps) {
    const u64 g = rotation_element(ctx, k);
    if (g != 1 && digits.limbs == 0) digits = decompose(ctx, ct.parts[1]);
    out.push_back(g == 1 ? ct : apply_galois(ctx, ct, digits, g, keys));
  }
  return out;
}

Ciphertext conjugate(const Context& ctx, const Ciphertext& ct, const GaloisKeys& keys) {
  check_two_parts(ct);
  return apply_galois(ctx, ct, decompose(ctx, ct.parts[1]), conjugation_element(ctx), keys);
}

}  // namespace ckks
