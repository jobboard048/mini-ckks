// Bridge used by tools/openfhe_check.py. Reads whitespace-separated text on
// standard input:
//
//   log_n limbs scale
//   q_i psi_i                      (one pair per limb)
//   P psi_P                        (the special prime)
//   s                              (limbs * N residues, NTT form)
//
// followed by the data the mode needs:
//
//   decrypt      ciphertext -> decoded slots
//   square       ciphertext -> residues of rescale(multiply(ct, ct))
//   encrypt      count, real values -> residues of a fresh ciphertext
//   relin_key    nothing -> residues of a relinearization key
//   relinearize  key, ciphertext -> residues of the relinearized ciphertext
//   rotate       steps, key, ciphertext -> residues of the rotated ciphertext
//
// A ciphertext is its number of parts and of limbs, then residues in NTT form.
// A key is, for each of the `limbs` digits, the residues of b then those of a.
#include <cstdio>
#include <iostream>
#include <string>

#include "ckks/keyswitch.hpp"

using namespace ckks;

namespace {

template <class T>
T read() {
  T value;
  if (!(std::cin >> value)) throw std::runtime_error("unexpected end of input");
  return value;
}

RnsPoly read_poly(const Context& ctx, std::size_t limbs) {
  RnsPoly p(ctx.n(), limbs, /*ntt_form=*/true);
  for (std::size_t i = 0; i < limbs; ++i)
    for (std::size_t j = 0; j < p.n(); ++j) {
      p.limb(i)[j] = read<u64>();
      if (p.limb(i)[j] >= ctx.modulus(i).value()) throw std::runtime_error("residue out of range");
    }
  return p;
}

void print_poly(const RnsPoly& p) {
  for (std::size_t i = 0; i < p.limbs(); ++i)
    for (std::size_t j = 0; j < p.n(); ++j)
      std::printf("%llu\n", static_cast<unsigned long long>(p.limb(i)[j]));
}

// OpenFHE stores the secret key without the special prime. Its coefficients are
// -1, 0 or 1, so they can be recovered and reduced modulo that prime as well.
SecretKey read_secret_key(const Context& ctx) {
  const RnsPoly given = read_poly(ctx, ctx.max_limbs());
  RnsPoly coefficients = given;
  from_ntt(ctx, coefficients);
  std::vector<i64> s;
  for (double c : to_centered_doubles(ctx, coefficients)) s.push_back(static_cast<i64>(c));
  SecretKey sk{from_signed_ntt(ctx, s, ctx.total_limbs())};
  if (!(first_limbs(sk.s, ctx.max_limbs()) == given))
    throw std::runtime_error("the secret key does not have small coefficients");
  return sk;
}

Ciphertext read_ciphertext(const Context& ctx) {
  Ciphertext ct;
  ct.scale = ctx.scale();
  const auto parts = read<std::size_t>();
  const auto limbs = read<std::size_t>();
  for (std::size_t k = 0; k < parts; ++k) ct.parts.push_back(read_poly(ctx, limbs));
  return ct;
}

KeySwitchKey read_key(const Context& ctx) {
  KeySwitchKey key;
  for (std::size_t j = 0; j < ctx.max_limbs(); ++j) {
    key.b.push_back(read_poly(ctx, ctx.total_limbs()));
    key.a.push_back(read_poly(ctx, ctx.total_limbs()));
  }
  return key;
}

void print_ciphertext(const Ciphertext& ct) {
  for (const RnsPoly& part : ct.parts) print_poly(part);
}

}  // namespace

int main(int argc, char** argv) try {
  std::ios::sync_with_stdio(false);
  const std::string mode = argc == 2 ? argv[1] : "";

  const int log_n = read<int>();
  const auto limbs = read<std::size_t>();
  const double scale = read<double>();
  std::vector<NttPrime> primes(limbs + 1);
  for (NttPrime& p : primes) {
    p.q = read<u64>();
    p.psi = read<u64>();
  }
  const NttPrime special = primes.back();
  primes.pop_back();
  const Context ctx(log_n, primes, special, scale);
  const Encoder encoder(ctx);
  const SecretKey sk = read_secret_key(ctx);
  Prng prng;

  if (mode == "decrypt") {
    for (const auto& v : encoder.decode(decrypt(ctx, sk, read_ciphertext(ctx))))
      std::printf("%.17g %.17g\n", v.real(), v.imag());
  } else if (mode == "square") {
    const Ciphertext ct = read_ciphertext(ctx);
    print_ciphertext(rescale(ctx, multiply(ctx, ct, ct)));
  } else if (mode == "encrypt") {
    std::vector<std::complex<double>> values(read<std::size_t>());
    for (auto& v : values) v = read<double>();
    const PublicKey pk = generate_public_key(ctx, sk, prng);
    print_ciphertext(encrypt(ctx, pk, encoder.encode(values), prng));
  } else if (mode == "relin_key") {
    const KeySwitchKey key = generate_relinearization_key(ctx, sk, prng);
    for (std::size_t j = 0; j < limbs; ++j) {
      print_poly(key.b[j]);
      print_poly(key.a[j]);
    }
  } else if (mode == "relinearize") {
    const KeySwitchKey key = read_key(ctx);
    print_ciphertext(relinearize(ctx, read_ciphertext(ctx), key));
  } else if (mode == "rotate") {
    const int steps = read<int>();
    const GaloisKeys keys = {{rotation_element(ctx, steps), read_key(ctx)}};
    print_ciphertext(rotate(ctx, read_ciphertext(ctx), steps, keys));
  } else {
    throw std::runtime_error("unknown mode '" + mode + "'");
  }
} catch (const std::exception& e) {
  std::cerr << "openfhe_interop: " << e.what() << "\n";
  return 1;
}
