// Key switching, and the two operations built on it: relinearization and slot
// rotation.
//
// Multiplying and rotating leave ciphertext parts that must be multiplied by
// something other than s to decrypt: s^2, or s with its coefficients permuted.
// Key switching turns c*s' into d0 + d1*s, using a public "encryption" of s'
// under s.
//
// Encrypting s' directly and multiplying by c would multiply the noise by c,
// which is as large as Q. Two ideas keep the noise small (hybrid key switching
// with one prime per digit):
//   - c is split into digits c_j = c mod q_j, each smaller than one prime. With
//     integers T_j that are 1 modulo q_j and 0 modulo the other primes, the sum
//     of c_j*T_j equals c modulo Q.
//   - the key encrypts P*T_j*s' modulo Q*P. Dividing the result by the special
//     prime P at the end also divides the noise by P.
#pragma once

#include <map>
#include <utility>
#include <vector>

#include "ckks/scheme.hpp"

namespace ckks {

// Digit j satisfies b[j] + a[j]*s = e_j + P*T_j*s' modulo Q*P.
// All polynomials are in NTT form with total_limbs() limbs.
struct KeySwitchKey {
  std::vector<RnsPoly> b, a;
};

// Makes a key that switches from `from` (s' above) to `to` (s above). Both are
// in NTT form with total_limbs() limbs.
KeySwitchKey generate_key_switch_key(const Context& ctx, const RnsPoly& from, const RnsPoly& to,
                                     Prng& prng);

// The digits of a polynomial with `limbs` limbs. Each one has limbs + 1 limbs in
// NTT form: modulo q_0, ..., q_(limbs-1), and modulo the special prime last.
struct Digits {
  std::size_t limbs = 0;
  std::vector<RnsPoly> polys;
};

// The expensive half of key switching, which does not depend on the key. c is
// in NTT form, with any number of limbs up to max_limbs().
Digits decompose(const Context& ctx, const RnsPoly& c);

// Returns (d0, d1) with d0 + d1*to = c*from + small noise.
std::pair<RnsPoly, RnsPoly> switch_key(const Context& ctx, const Digits& c,
                                       const KeySwitchKey& key);
std::pair<RnsPoly, RnsPoly> switch_key(const Context& ctx, const RnsPoly& c,
                                       const KeySwitchKey& key);

// Relinearization: brings the three parts of a product back to two.
KeySwitchKey generate_relinearization_key(const Context& ctx, const SecretKey& sk, Prng& prng);
Ciphertext relinearize(const Context& ctx, const Ciphertext& ct, const KeySwitchKey& key);

// The g for which X -> X^g rotates the slots left by `steps`. Negative steps
// rotate right.
u64 rotation_element(const Context& ctx, int steps);
// The g for which X -> X^g conjugates every slot.
u64 conjugation_element(const Context& ctx);

// One key per automorphism X -> X^g, indexed by g.
using GaloisKeys = std::map<u64, KeySwitchKey>;

// Makes keys for the given rotations, and for conjugation if asked.
GaloisKeys generate_galois_keys(const Context& ctx, const SecretKey& sk,
                                const std::vector<int>& steps, bool conjugation, Prng& prng);

// Slot i of the result is slot i + steps of the input, cyclically over the N/2
// slots. Throws if `keys` has no key for this rotation.
Ciphertext rotate(const Context& ctx, const Ciphertext& ct, int steps, const GaloisKeys& keys);
// Same as calling rotate() for each step count, but the ciphertext is split
// into digits only once ("hoisting").
std::vector<Ciphertext> rotate_many(const Context& ctx, const Ciphertext& ct,
                                    const std::vector<int>& steps, const GaloisKeys& keys);
Ciphertext conjugate(const Context& ctx, const Ciphertext& ct, const GaloisKeys& keys);

}  // namespace ckks
