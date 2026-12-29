// The model owner's side. It computes on data it cannot read: this program has
// no secret key and never loads one.
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

#ifdef __GLIBC__
#include <malloc.h>
#endif

#include "ckks/gpu.hpp"
#include "protocol.hpp"

using namespace ckks;
namespace fs = std::filesystem;

namespace {

// By default, glibc gets memory for each polynomial from the system and gives
// it back right after. That takes time and makes threads wait for each other,
// so keep the memory for the next polynomial instead.
void reuse_memory() {
#ifdef __GLIBC__
  mallopt(M_MMAP_THRESHOLD, 1 << 30);
  mallopt(M_TRIM_THRESHOLD, 1 << 30);
  mallopt(M_TOP_PAD, 1 << 26);
#endif
}

struct Network {
  LinearLayer first, second;
};

// The text format written by training/train.py: each linear layer is its shape,
// its weights row by row and its biases.
Network load_network(const Context& ctx, const Encoder& encoder, const fs::path& path) {
  std::ifstream in(path);
  const auto fail = [&] {
    throw std::runtime_error(path.string() + " is not a valid model for this network");
  };
  const auto expect = [&](const std::string& word) {
    std::string found;
    if (!(in >> found) || found != word) fail();
  };
  const auto linear = [&](std::size_t rows, std::size_t cols, std::size_t limbs) {
    expect("linear");
    expect(std::to_string(rows));
    expect(std::to_string(cols));
    Matrix weights{rows, cols, std::vector<double>(rows * cols)};
    std::vector<double> bias(rows);
    for (auto* values : {&weights.values, &bias})
      for (double& v : *values)
        if (!(in >> v) || !std::isfinite(v)) fail();
    return encode_linear(ctx, encoder, weights, bias, limbs);
  };
  expect("mini-ckks-model");
  expect("1");
  // Each layer, activation included, uses one level: 4 limbs, 3, 2, then 1.
  LinearLayer first = linear(protocol::kHidden, protocol::kPixels, ctx.max_limbs());
  expect("square");
  LinearLayer second = linear(protocol::kClasses, protocol::kHidden, ctx.max_limbs() - 2);
  return {std::move(first), std::move(second)};
}

Ciphertext run(const Context& ctx, const Encoder& encoder, const Network& network,
               const EvaluationKeys& keys, const Ciphertext& image) {
  const Ciphertext hidden = apply_linear(ctx, encoder, network.first, image, keys.galois);
  const Ciphertext activated = square(ctx, hidden, keys.relin);
  return apply_linear(ctx, encoder, network.second, activated, keys.galois);
}

// The same network, with its weights and the client's keys in GPU memory.
class GpuNetwork {
 public:
  GpuNetwork(const Context& ctx, const Network& network, const EvaluationKeys& keys)
      : engine_(ctx),
        first_(engine_.upload(network.first)),
        second_(engine_.upload(network.second)),
        relin_key_(engine_.upload(keys.relin)),
        galois_keys_(engine_.upload(keys.galois)) {}

  std::string device() const { return engine_.device(); }

  Ciphertext run(const Ciphertext& image) {
    const gpu::Ciphertext input = engine_.upload(image);
    const gpu::Ciphertext hidden = engine_.apply_linear(first_, input, galois_keys_);
    const gpu::Ciphertext activated = engine_.square(hidden, relin_key_);
    return engine_.download(engine_.apply_linear(second_, activated, galois_keys_));
  }

 private:
  gpu::Engine engine_;
  gpu::LinearLayer first_, second_;
  gpu::SwitchKey relin_key_;
  gpu::GaloisKeys galois_keys_;
};

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 3 && argc != 4) {
    std::cerr << "usage: server <model file> <shared folder> [threads | gpu]\n";
    return 2;
  }
  reuse_memory();
  const fs::path shared = argv[2];
  const bool use_gpu = argc == 4 && std::string(argv[3]) == "gpu";
  // One thread is enough to keep a GPU busy.
  const int threads = argc == 4 && !use_gpu ? std::stoi(argv[3]) : 1;
  if (threads < 1 || threads > 256) throw std::runtime_error("invalid number of threads");

  const Context ctx = protocol::make_context();
  const Encoder encoder(ctx);
  const Network network = load_network(ctx, encoder, argv[1]);
  const EvaluationKeys keys = load_evaluation_keys(shared / protocol::kEvaluationKeys, ctx);

  std::optional<GpuNetwork> gpu_network;
  if (use_gpu) gpu_network.emplace(ctx, network, keys);
  const auto answer = [&](const Ciphertext& image) {
    return use_gpu ? gpu_network->run(image) : run(ctx, encoder, network, keys, image);
  };

  std::vector<protocol::IndexedFile> inputs = protocol::find_files(shared, "input_");
  std::erase_if(inputs, [&](const auto& input) {
    return fs::exists(shared / protocol::file_name("output_", input.index));
  });

  // Images are independent, so each thread takes the next one from the list.
  std::atomic<std::size_t> next = 0, failed = 0;
  std::mutex log;
  const auto work = [&] {
    for (std::size_t i; (i = next++) < inputs.size();) {
      try {
        const Ciphertext image = load_ciphertext(inputs[i].path, ctx);
        save(shared / protocol::file_name("output_", inputs[i].index), ctx, answer(image));
      } catch (const std::exception& e) {
        // One bad file must not stop the others.
        ++failed;
        const std::lock_guard lock(log);
        std::cerr << "server: skipped an input: " << e.what() << "\n";
      }
    }
  };
  const auto start = std::chrono::steady_clock::now();
  {
    std::vector<std::jthread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(work);
  }
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  std::cout << "answered " << inputs.size() - failed << " images in " << elapsed.count()
            << " s with "
            << (use_gpu ? gpu_network->device() : std::to_string(threads) + " threads") << "\n";
  return failed == 0 ? 0 : 1;
} catch (const std::exception& e) {
  std::cerr << "server: " << e.what() << "\n";
  return 1;
}
