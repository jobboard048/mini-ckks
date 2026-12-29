#include "ckks/serialize.hpp"

#include <bit>
#include <cmath>
#include <fstream>
#include <string>
#include <utility>

namespace ckks {

static_assert(std::endian::native == std::endian::little, "files are written in memory order");

namespace {

namespace fs = std::filesystem;

constexpr u64 kMagic = 0x31'53'4b'4b'43'4e'4d;  // "MNCKKS1"
constexpr std::size_t kHeaderWords = 3;

enum class Kind : u64 { kSecretKey = 1, kPublicKey = 2, kEvaluationKeys = 3, kCiphertext = 4 };

// Identifies the ring and the primes. The roots of unity count too, because
// they decide the order of values in NTT form.
u64 fingerprint(const Context& ctx) {
  std::vector<u64> words = {static_cast<u64>(ctx.log_n()), ctx.max_limbs(), ctx.total_limbs()};
  for (std::size_t i = 0; i < ctx.total_limbs(); ++i) {
    words.push_back(ctx.modulus(i).value());
    words.push_back(ctx.ntt(i).psi());
  }
  return checksum(words);
}

class Writer {
 public:
  Writer(const Context& ctx, Kind kind) : words_{kMagic, static_cast<u64>(kind), fingerprint(ctx)} {}

  void word(u64 value) { words_.push_back(value); }
  void poly(const RnsPoly& p) {
    if (!p.ntt_form()) throw std::invalid_argument("save: polynomials must be in NTT form");
    words_.insert(words_.end(), p.limb(0), p.limb(0) + p.limbs() * p.n());
  }
  void key(const KeySwitchKey& k) {
    for (std::size_t j = 0; j < k.b.size(); ++j) {
      poly(k.b[j]);
      poly(k.a[j]);
    }
  }

  void write(const fs::path& path, bool owner_only = false) {
    words_.push_back(checksum(words_));
    fs::path partial = path;
    partial += ".partial";
    {
      std::ofstream out(partial, std::ios::binary | std::ios::trunc);
      // Restrict access while the file is still empty.
      if (out && owner_only)
        fs::permissions(partial, fs::perms::owner_read | fs::perms::owner_write);
      out.write(reinterpret_cast<const char*>(words_.data()),
                static_cast<std::streamsize>(words_.size() * sizeof(u64)));
      out.close();
      if (!out) throw std::runtime_error("cannot write " + path.string());
    }
    fs::rename(partial, path);
  }

 private:
  std::vector<u64> words_;
};

class Reader {
 public:
  Reader(const fs::path& path, const Context& ctx, Kind kind) : path_(path), ctx_(ctx) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) fail("cannot open the file");
    const std::streamoff size = in.tellg();
    if (size < 0 || size % sizeof(u64) != 0) fail("truncated or damaged");
    words_.resize(static_cast<std::size_t>(size) / sizeof(u64));
    if (words_.size() < kHeaderWords + 1) fail("truncated or damaged");
    in.seekg(0);
    in.read(reinterpret_cast<char*>(words_.data()), size);
    if (!in) fail("cannot read the file");

    if (words_[0] != kMagic) fail("not a mini-ckks file");
    if (words_.back() != checksum(std::span(words_).first(words_.size() - 1)))
      fail("truncated or damaged");
    if (words_[1] != static_cast<u64>(kind)) fail("contains another kind of object");
    if (words_[2] != fingerprint(ctx)) fail("made with other parameters");
    words_.pop_back();
  }

  u64 word() {
    if (next_ == words_.size()) fail("contents are too short");
    return words_[next_++];
  }

  RnsPoly poly(std::size_t limbs) {
    const std::size_t n = ctx_.n();
    // Checked before allocating: the size comes from the file.
    if (words_.size() - next_ < limbs * n) fail("contents are too short");
    RnsPoly p(n, limbs, /*ntt_form=*/true);
    for (std::size_t i = 0; i < limbs; ++i) {
      const u64 q = ctx_.modulus(i).value();
      for (std::size_t j = 0; j < n; ++j) {
        const u64 value = words_[next_++];
        if (value >= q) fail("residue out of range");
        p.limb(i)[j] = value;
      }
    }
    return p;
  }

  KeySwitchKey key() {
    KeySwitchKey k;
    for (std::size_t j = 0; j < ctx_.max_limbs(); ++j) {
      k.b.push_back(poly(ctx_.total_limbs()));
      k.a.push_back(poly(ctx_.total_limbs()));
    }
    return k;
  }

  // To be called once everything has been read.
  void finish() const {
    if (next_ != words_.size()) fail("contents are too long");
  }

  [[noreturn]] void fail(const std::string& reason) const {
    throw std::runtime_error(path_.string() + ": " + reason);
  }

 private:
  fs::path path_;
  const Context& ctx_;
  std::vector<u64> words_;
  std::size_t next_ = kHeaderWords;
};

}  // namespace

// Each step is a bijection of the running value for a given word, and of the
// word for a given running value, so changing a single word is always detected.
u64 checksum(std::span<const u64> words) {
  u64 h = 0xcbf29ce484222325;
  for (u64 w : words) {
    h = (h ^ w) * 0x9e3779b97f4a7c15;
    h ^= h >> 32;
  }
  return h;
}

void save(const fs::path& path, const Context& ctx, const SecretKey& sk) {
  Writer w(ctx, Kind::kSecretKey);
  w.poly(sk.s);
  w.write(path, /*owner_only=*/true);
}

void save(const fs::path& path, const Context& ctx, const PublicKey& pk) {
  Writer w(ctx, Kind::kPublicKey);
  w.poly(pk.b);
  w.poly(pk.a);
  w.write(path);
}

void save(const fs::path& path, const Context& ctx, const EvaluationKeys& keys) {
  Writer w(ctx, Kind::kEvaluationKeys);
  w.key(keys.relin);
  w.word(keys.galois.size());
  for (const auto& [g, key] : keys.galois) {
    w.word(g);
    w.key(key);
  }
  w.write(path);
}

void save(const fs::path& path, const Context& ctx, const Ciphertext& ct) {
  Writer w(ctx, Kind::kCiphertext);
  w.word(ct.parts.size());
  w.word(ct.limbs());
  w.word(std::bit_cast<u64>(ct.scale));
  for (const RnsPoly& part : ct.parts) w.poly(part);
  w.write(path);
}

SecretKey load_secret_key(const fs::path& path, const Context& ctx) {
  Reader r(path, ctx, Kind::kSecretKey);
  SecretKey sk{r.poly(ctx.total_limbs())};
  r.finish();
  return sk;
}

PublicKey load_public_key(const fs::path& path, const Context& ctx) {
  Reader r(path, ctx, Kind::kPublicKey);
  PublicKey pk;
  pk.b = r.poly(ctx.max_limbs());
  pk.a = r.poly(ctx.max_limbs());
  r.finish();
  return pk;
}

EvaluationKeys load_evaluation_keys(const fs::path& path, const Context& ctx) {
  Reader r(path, ctx, Kind::kEvaluationKeys);
  EvaluationKeys keys;
  keys.relin = r.key();
  const u64 count = r.word();
  for (u64 i = 0; i < count; ++i) {
    const u64 g = r.word();
    if (g % 2 == 0 || g >= 2 * ctx.n()) r.fail("invalid rotation");
    if (!keys.galois.emplace(g, r.key()).second) r.fail("repeated rotation");
  }
  r.finish();
  return keys;
}

Ciphertext load_ciphertext(const fs::path& path, const Context& ctx) {
  Reader r(path, ctx, Kind::kCiphertext);
  const u64 parts = r.word(), limbs = r.word();
  Ciphertext ct;
  ct.scale = std::bit_cast<double>(r.word());
  if (parts < 1 || parts > 16) r.fail("invalid number of parts");
  if (limbs < 1 || limbs > ctx.max_limbs()) r.fail("invalid number of limbs");
  if (!(ct.scale >= 1 && std::log2(ct.scale) < ctx.log2_q(limbs))) r.fail("invalid scale");
  for (u64 k = 0; k < parts; ++k) ct.parts.push_back(r.poly(limbs));
  r.finish();
  return ct;
}

}  // namespace ckks
