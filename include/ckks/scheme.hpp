// CKKS key generation, encryption and homomorphic operations.
#pragma once

#include <vector>

#include "ckks/context.hpp"
#include "ckks/encoder.hpp"
#include "ckks/poly.hpp"
#include "ckks/sampling.hpp"

namespace ckks {

struct SecretKey {
  RnsPoly s;  // NTT form, all limbs including the special prime
};

// An encryption of zero: b + a*s = e.
struct PublicKey {
  RnsPoly b, a;  // NTT form, max_limbs() limbs
};

// Decrypts to parts[0] + parts[1]*s + parts[2]*s^2 + ...
// Fresh ciphertexts have two parts. Multiplying adds parts; relinearize() in
// keyswitch.hpp brings the count back to two.
struct Ciphertext {
  std::vector<RnsPoly> parts;  // NTT form
  double scale = 0;

  std::size_t limbs() const { return parts.at(0).limbs(); }
};

SecretKey generate_secret_key(const Context& ctx, Prng& prng);
PublicKey generate_public_key(const Context& ctx, const SecretKey& sk, Prng& prng);

Ciphertext encrypt(const Context& ctx, const PublicKey& pk, const Plaintext& pt, Prng& prng);

// The result contains the encryption noise. Showing it to someone who can
// choose the inputs leaks the secret key (Li-Micciancio, EUROCRYPT 2021), so
// only the key owner should see it.
Plaintext decrypt(const Context& ctx, const SecretKey& sk, const Ciphertext& ct);

// Additions need equal limb counts and scales.
Ciphertext add(const Context& ctx, const Ciphertext& a, const Ciphertext& b);
Ciphertext sub(const Context& ctx, const Ciphertext& a, const Ciphertext& b);
Ciphertext add_plain(const Context& ctx, const Ciphertext& a, const Plaintext& b);

// Multiplications need equal limb counts. Scales multiply, so follow them with
// a rescale.
Ciphertext multiply(const Context& ctx, const Ciphertext& a, const Ciphertext& b);
Ciphertext multiply_plain(const Context& ctx, const Ciphertext& a, const Plaintext& b);

// The same real number in every slot, without encoding. multiply_constant
// rounds value * scale to an integer and multiplies the scale by `scale`.
Ciphertext add_constant(const Context& ctx, const Ciphertext& a, double value);
Ciphertext multiply_constant(const Context& ctx, const Ciphertext& a, double value, double scale);

// Divides the ciphertext and its scale by the last prime, consuming one limb.
Ciphertext rescale(const Context& ctx, const Ciphertext& a);

// Drops limbs without changing the message or the scale.
Ciphertext drop_to_limbs(const Ciphertext& a, std::size_t limbs);

}  // namespace ckks
