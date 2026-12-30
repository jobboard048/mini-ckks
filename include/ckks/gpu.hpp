// The server's side of CKKS on an NVIDIA GPU: what encrypted neural networks
// need, with the same results as the CPU version, bit for bit.
//
// This header is plain C++. Only src/gpu/ needs the CUDA compiler. Without
// CUDA, the same code runs on the CPU, slowly: that is for testing it.
//
// Objects here live in GPU memory. Copying one copies a reference, which is safe
// because no function modifies its arguments. Work is queued: a function can
// return before the GPU is done, and download() waits for the result.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "ckks/operators.hpp"

namespace ckks::gpu {

// GPU memory, freed with its last reference. The CPU must not read it.
using Memory = std::shared_ptr<u64[]>;

struct Ciphertext {
  Memory data;  // part 0 then part 1..., each made of `limbs` arrays of N residues
  std::size_t parts = 0, limbs = 0;
  bool ntt_form = true;
  double scale = 0;
};

struct SwitchKey {
  Memory data;  // [b or a][digit][prime][N]
};
using GaloisKeys = std::map<u64, SwitchKey>;

struct LinearLayer {
  MatrixPlan plan;
  std::size_t limbs = 0;
  double weight_scale = 0;
  Memory diagonals;  // [diagonal][limb][N]
  std::vector<double> bias;
  // The bias in encoded form. Its scale is only known when the layer is first
  // applied, and does not change afterwards.
  Memory encoded_bias;
  double encoded_bias_scale = 0;
};

// How long the GPU spent in one kind of kernel.
struct KernelTime {
  std::string name;
  int launches = 0;
  double milliseconds = 0;
};

// Holds the tables of a context in GPU memory. Use it from one thread at a time.
class Engine {
 public:
  // The context must outlive the engine, and have N >= 1024. Throws if there is
  // no usable GPU.
  explicit Engine(const Context& ctx);
  ~Engine();

  // The name of the GPU, or "CPU emulation".
  std::string device() const;
  // Waits for all the queued work, to measure time.
  void wait() const;
  // The time spent in each kernel since the last call, by all engines. Empty
  // unless compiled with CKKS_PROFILE, because measuring slows everything down.
  std::vector<KernelTime> profile() const;

  Ciphertext upload(const ckks::Ciphertext& ct) const;
  SwitchKey upload(const KeySwitchKey& key) const;
  GaloisKeys upload(const ckks::GaloisKeys& keys) const;
  LinearLayer upload(const ckks::LinearLayer& layer) const;
  ckks::Ciphertext download(const Ciphertext& ct) const;

  // Transform every part. Also works with the special prime as last limb.
  Ciphertext to_ntt(const Ciphertext& ct) const;
  Ciphertext from_ntt(const Ciphertext& ct) const;

  // Same as the functions of the same name on the CPU.
  Ciphertext rescale(const Ciphertext& ct) const;
  Ciphertext rotate(const Ciphertext& ct, int steps, const GaloisKeys& keys) const;
  std::vector<Ciphertext> rotate_many(const Ciphertext& ct, const std::vector<int>& steps,
                                      const GaloisKeys& keys) const;
  Ciphertext square(const Ciphertext& ct, const SwitchKey& relin_key) const;
  // Stores the encoded bias in the layer the first time.
  Ciphertext apply_linear(LinearLayer& layer, const Ciphertext& ct, const GaloisKeys& keys) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ckks::gpu
