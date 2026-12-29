#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <string>

#include "check.hpp"
#include "ckks/serialize.hpp"

using namespace ckks;
namespace fs = std::filesystem;

namespace {

std::vector<u64> read_words(const fs::path& path) {
  std::vector<u64> words(fs::file_size(path) / sizeof(u64));
  std::ifstream(path, std::ios::binary)
      .read(reinterpret_cast<char*>(words.data()),
            static_cast<std::streamsize>(words.size() * sizeof(u64)));
  return words;
}

void write_bytes(const fs::path& path, const std::vector<u64>& words, std::size_t bytes) {
  std::ofstream(path, std::ios::binary)
      .write(reinterpret_cast<const char*>(words.data()), static_cast<std::streamsize>(bytes));
}

// True if loading fails with a message that contains `reason`.
bool rejected(const std::function<void()>& load, const std::string& reason) {
  try {
    load();
  } catch (const std::runtime_error& e) {
    if (std::string(e.what()).find(reason) != std::string::npos) return true;
    std::cerr << "rejected for another reason: " << e.what() << "\n";
    return false;
  }
  std::cerr << "accepted, expected: " << reason << "\n";
  return false;
}

bool operator==(const KeySwitchKey& x, const KeySwitchKey& y) { return x.b == y.b && x.a == y.a; }

}  // namespace

int main() {
  const fs::path dir = fs::temp_directory_path() / "mini-ckks-test-serialize";
  fs::create_directories(dir);
  const fs::path file = dir / "object.bin";

  const Context ctx(Params{6, {50, 40, 40}, 30, true});
  Prng prng(Prng::Seed{10});
  const SecretKey sk = generate_secret_key(ctx, prng);
  const PublicKey pk = generate_public_key(ctx, sk, prng);
  const EvaluationKeys keys{generate_relinearization_key(ctx, sk, prng),
                            generate_galois_keys(ctx, sk, {1, 2, -5}, true, prng)};
  const Encoder encoder(ctx);
  const Ciphertext ct = drop_to_limbs(encrypt(ctx, pk, encoder.encode({0.5, -1}), prng), 2);

  // What is loaded is exactly what was saved.
  save(file, ctx, sk);
  CHECK(load_secret_key(file, ctx).s == sk.s);
  CHECK((fs::status(file).permissions() & (fs::perms::group_all | fs::perms::others_all)) ==
        fs::perms::none);
  save(file, ctx, pk);
  CHECK(load_public_key(file, ctx).b == pk.b && load_public_key(file, ctx).a == pk.a);
  save(file, ctx, keys);
  {
    const EvaluationKeys loaded = load_evaluation_keys(file, ctx);
    CHECK(loaded.relin == keys.relin);
    CHECK(loaded.galois.size() == 4);
    for (const auto& [g, key] : keys.galois) CHECK(loaded.galois.at(g) == key);
    // A count that promises more keys than the file holds.
    std::vector<u64> words = read_words(file);
    const std::size_t count_at = 3 + 2 * 3 * 4 * ctx.n();
    CHECK(words[count_at] == 4);
    words[count_at] = ~u64{0};
    words.back() = checksum(std::span(words).first(words.size() - 1));
    write_bytes(file, words, words.size() * 8);
    CHECK(rejected([&] { load_evaluation_keys(file, ctx); }, "too short"));
  }
  save(file, ctx, ct);
  {
    const Ciphertext loaded = load_ciphertext(file, ctx);
    CHECK(loaded.parts == ct.parts && loaded.scale == ct.scale);
  }
  CHECK(!fs::exists(dir / "object.bin.partial"));

  const auto load = [&] { load_ciphertext(file, ctx); };
  const std::vector<u64> good = read_words(file);

  // Accidental damage: any length, and any flipped bit.
  for (std::size_t bytes : {std::size_t{0}, std::size_t{8}, std::size_t{24}, std::size_t{32},
                            good.size() * 8 - 8, good.size() * 8 - 1}) {
    write_bytes(file, good, bytes);
    CHECK_THROWS(load());
  }
  for (std::size_t bit = 0; bit < good.size() * 64; bit += 61) {
    std::vector<u64> words = good;
    words[bit / 64] ^= u64{1} << (bit % 64);
    write_bytes(file, words, words.size() * 8);
    CHECK_THROWS(load());
  }

  // Deliberate damage, with a correct checksum.
  const auto forge = [&](const std::function<void(std::vector<u64>&)>& change) {
    std::vector<u64> words(good.begin(), good.end() - 1);
    change(words);
    words.push_back(checksum(words));
    write_bytes(file, words, words.size() * 8);
  };
  forge([](auto&) {});
  load();  // the forging itself is sound
  forge([&](auto& w) { w[6] = ctx.modulus(0).value(); });
  CHECK(rejected(load, "residue out of range"));
  forge([&](auto& w) { w.back() = ~u64{0}; });
  CHECK(rejected(load, "residue out of range"));
  forge([](auto& w) { w.push_back(0); });
  CHECK(rejected(load, "too long"));
  forge([](auto& w) { w[3] = 3; });
  CHECK(rejected(load, "too short"));
  for (u64 parts : {u64{0}, u64{17}, ~u64{0}}) {
    forge([&](auto& w) { w[3] = parts; });
    CHECK(rejected(load, "number of parts"));
  }
  for (u64 limbs : {u64{0}, u64{4}, ~u64{0}}) {
    forge([&](auto& w) { w[4] = limbs; });
    CHECK(rejected(load, "number of limbs"));
  }
  for (double scale : {0.0, -1.0, 1e300, std::numeric_limits<double>::infinity(), std::nan("")}) {
    forge([&](auto& w) { w[5] = std::bit_cast<u64>(scale); });
    CHECK(rejected(load, "invalid scale"));
  }

  // A valid file, used wrongly.
  save(file, ctx, ct);
  CHECK(rejected([&] { load_secret_key(file, ctx); }, "another kind"));
  const Context other(Params{6, {50, 40, 41}, 30, true});
  CHECK(rejected([&] { load_ciphertext(file, other); }, "other parameters"));
  CHECK(rejected([&] { load_ciphertext(dir / "missing.bin", ctx); }, "cannot open"));

  fs::remove_all(dir);
  return report("serialize");
}
