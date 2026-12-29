// Files for keys and ciphertexts.
//
// A file is a sequence of little-endian 64-bit words:
//
//   magic | kind | context fingerprint | contents | checksum
//
// Loading never trusts the file. It rejects anything truncated, damaged, of the
// wrong kind or made with other parameters, and it checks what the arithmetic
// relies on, such as every residue being smaller than its prime. The checksum
// only detects accidents: anyone can compute it, so it does not prove where a
// file comes from.
#pragma once

#include <filesystem>
#include <span>

#include "ckks/keyswitch.hpp"

namespace ckks {

// Everything a server needs to compute. It is safe to publish.
struct EvaluationKeys {
  KeySwitchKey relin;
  GaloisKeys galois;
};

// Files appear under their final name only once complete, so another program
// can watch the folder. Secret keys are readable by their owner only.
void save(const std::filesystem::path& path, const Context& ctx, const SecretKey& sk);
void save(const std::filesystem::path& path, const Context& ctx, const PublicKey& pk);
void save(const std::filesystem::path& path, const Context& ctx, const EvaluationKeys& keys);
void save(const std::filesystem::path& path, const Context& ctx, const Ciphertext& ct);

// These throw std::runtime_error, with the file name, if the file is not valid.
SecretKey load_secret_key(const std::filesystem::path& path, const Context& ctx);
PublicKey load_public_key(const std::filesystem::path& path, const Context& ctx);
EvaluationKeys load_evaluation_keys(const std::filesystem::path& path, const Context& ctx);
Ciphertext load_ciphertext(const std::filesystem::path& path, const Context& ctx);

// The checksum that ends each file. Exposed for the tests.
u64 checksum(std::span<const u64> words);

}  // namespace ckks
