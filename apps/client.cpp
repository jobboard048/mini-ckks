// The data owner's side. The secret key never leaves the private folder.
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

#include "protocol.hpp"

using namespace ckks;
namespace fs = std::filesystem;

namespace {

constexpr const char* kUsage =
    "usage:\n"
    "  client keygen  <private folder> <shared folder>\n"
    "  client encrypt <private folder> <shared folder> <MNIST image file> <first> <count>\n"
    "  client decrypt <private folder> <shared folder>\n";

void keygen(const Context& ctx, const fs::path& private_folder, const fs::path& shared) {
  fs::create_directories(private_folder);
  fs::create_directories(shared);
  if (fs::exists(private_folder / "secret_key.bin"))
    throw std::runtime_error("there is already a key in " + private_folder.string());

  Prng prng;
  const SecretKey sk = generate_secret_key(ctx, prng);
  std::vector<int> steps = rotation_steps(protocol::first_plan(ctx));
  for (int s : rotation_steps(protocol::second_plan(ctx))) steps.push_back(s);

  save(private_folder / "secret_key.bin", ctx, sk);
  save(private_folder / "public_key.bin", ctx, generate_public_key(ctx, sk, prng));
  save(shared / protocol::kEvaluationKeys, ctx,
       EvaluationKeys{generate_relinearization_key(ctx, sk, prng),
                      generate_galois_keys(ctx, sk, steps, false, prng)});
  std::cout << "wrote " << fs::file_size(shared / protocol::kEvaluationKeys) / 1000000
            << " MB of evaluation keys for the server\n";
}

// Images in the IDX format of the MNIST files: four big-endian 32-bit numbers
// (type, count, rows, columns), then one byte per pixel.
std::vector<unsigned char> read_image(const fs::path& path, std::size_t index) {
  std::ifstream in(path, std::ios::binary);
  unsigned char header[16] = {};
  in.read(reinterpret_cast<char*>(header), sizeof header);
  if (!in) throw std::runtime_error("cannot read " + path.string());
  const auto number = [&](int i) {
    return std::size_t{header[4 * i]} << 24 | std::size_t{header[4 * i + 1]} << 16 |
           std::size_t{header[4 * i + 2]} << 8 | std::size_t{header[4 * i + 3]};
  };
  if (number(0) != 0x803 || number(2) * number(3) != protocol::kPixels)
    throw std::runtime_error(path.string() + " is not a file of 28 x 28 images");
  if (index >= number(1)) throw std::runtime_error("there is no image " + std::to_string(index));

  std::vector<unsigned char> pixels(protocol::kPixels);
  in.seekg(static_cast<std::streamoff>(sizeof header + index * protocol::kPixels));
  in.read(reinterpret_cast<char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
  if (!in) throw std::runtime_error(path.string() + " is truncated");
  return pixels;
}

void draw(const std::vector<unsigned char>& pixels) {
  for (std::size_t i = 0; i < pixels.size(); ++i)
    std::cout << " .:+#@"[pixels[i] * 6 / 256] << " " << (i % 28 == 27 ? "\n" : "");
}

void encrypt_images(const Context& ctx, const fs::path& private_folder, const fs::path& shared,
                    const fs::path& images, std::size_t first, std::size_t count) {
  const PublicKey pk = load_public_key(private_folder / "public_key.bin", ctx);
  const Encoder encoder(ctx);
  const MatrixPlan plan = protocol::first_plan(ctx);
  Prng prng;
  for (std::size_t i = first; i < first + count; ++i) {
    const std::vector<unsigned char> pixels = read_image(images, i);
    if (count == 1) draw(pixels);
    std::vector<double> x;
    for (unsigned char p : pixels) x.push_back(p / 255.0);
    save(shared / protocol::file_name("input_", i), ctx,
         encrypt(ctx, pk, encoder.encode(pack_input(ctx, plan, x)), prng));
  }
  std::cout << "encrypted " << count << " images\n";
}

void decrypt_scores(const Context& ctx, const fs::path& private_folder, const fs::path& shared) {
  const SecretKey sk = load_secret_key(private_folder / "secret_key.bin", ctx);
  const Encoder encoder(ctx);
  const auto files = protocol::find_files(shared, "output_");
  std::ofstream csv(private_folder / "scores.csv");
  csv.precision(12);
  for (const auto& [index, path] : files) {
    const auto slots = encoder.decode(decrypt(ctx, sk, load_ciphertext(path, ctx)));
    std::size_t best = 0;
    csv << index;
    for (std::size_t c = 0; c < protocol::kClasses; ++c) {
      csv << "," << slots[c].real();
      if (slots[c].real() > slots[best].real()) best = c;
    }
    csv << "\n";
    if (files.size() <= 10) std::cout << "image " << index << " is a " << best << "\n";
  }
  csv.close();
  if (!csv) throw std::runtime_error("cannot write the scores");
  std::cout << "decrypted " << files.size() << " answers into "
            << (private_folder / "scores.csv").string() << "\n";
}

}  // namespace

int main(int argc, char** argv) try {
  const std::vector<std::string> args(argv + 1, argv + argc);
  const std::string command = args.empty() ? "" : args[0];
  const Context ctx = protocol::make_context();
  if (command == "keygen" && args.size() == 3) {
    keygen(ctx, args[1], args[2]);
  } else if (command == "encrypt" && args.size() == 6) {
    encrypt_images(ctx, args[1], args[2], args[3], std::stoul(args[4]), std::stoul(args[5]));
  } else if (command == "decrypt" && args.size() == 3) {
    decrypt_scores(ctx, args[1], args[2]);
  } else {
    std::cerr << kUsage;
    return 2;
  }
} catch (const std::exception& e) {
  std::cerr << "client: " << e.what() << "\n";
  return 1;
}
