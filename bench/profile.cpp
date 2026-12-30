// Shows which kernels the GPU spends its time in. Configure with
// -DCKKS_PROFILE=ON.
#include "ckks/gpu.hpp"
#include "workload.hpp"

using namespace ckks;

int main(int argc, char** argv) {
  const bench::Workload work(argc, argv);
  const Context ctx(work.params());
  const Encoder encoder(ctx);
  const gpu::Engine engine(ctx);
  Prng prng;

  const SecretKey sk = generate_secret_key(ctx, prng);
  const PublicKey pk = generate_public_key(ctx, sk, prng);
  const gpu::SwitchKey relin_key =
      engine.upload(generate_relinearization_key(ctx, sk, prng));
  const gpu::GaloisKeys keys =
      engine.upload(generate_galois_keys(ctx, sk, work.steps(ctx), false, prng));
  gpu::LinearLayer layer = engine.upload(
      encode_linear(ctx, encoder, work.weights1, work.bias1, ctx.max_limbs()));
  const Plaintext input = encoder.encode(pack_input(ctx, layer.plan, work.input));
  const gpu::Ciphertext x = engine.upload(encrypt(ctx, pk, input, prng));

  constexpr int kRuns = 20;
  const auto profile = [&](const char* name, auto operation) {
    operation();  // the first run allocates memory
    engine.wait();
    engine.profile();
    for (int i = 0; i < kRuns; ++i) operation();
    std::vector<gpu::KernelTime> times = engine.profile();
    std::sort(times.begin(), times.end(),
              [](const auto& a, const auto& b) { return a.milliseconds > b.milliseconds; });
    double total = 0;
    int launches = 0;
    for (const gpu::KernelTime& t : times) {
      total += t.milliseconds / kRuns;
      launches += t.launches / kRuns;
    }
    std::printf("\n%-40s %8s %10s %6s\n", name, "launches", "time", "");
    for (const gpu::KernelTime& t : times)
      std::printf("  %-38s %8d %7.3f ms %5.1f%%\n", t.name.c_str(), t.launches / kRuns,
                  t.milliseconds / kRuns, 100 * t.milliseconds / kRuns / total);
    std::printf("  %-38s %8d %7.3f ms\n", "total", launches, total);
  };
  std::printf("%s\n", engine.device().c_str());
  profile("rotation", [&] { engine.rotate(x, 1, keys); });
  profile("x^2", [&] { engine.square(x, relin_key); });
  profile("linear layer 784 -> 64", [&] { engine.apply_linear(layer, x, keys); });
  return 0;
}
