// Times mini-ckks on the CPU (one thread) or on the GPU. See workload.hpp.
//
// Usage: bench_mini_ckks cpu|gpu [log2(N)] [depth]
#include <cstring>

#include "ckks/gpu.hpp"
#include "workload.hpp"

using namespace ckks;

int main(int argc, char** argv) {
  const bool use_gpu = argc > 1 && std::strcmp(argv[1], "gpu") == 0;
  if (!use_gpu && (argc < 2 || std::strcmp(argv[1], "cpu") != 0)) {
    std::fprintf(stderr, "usage: %s cpu|gpu [log2(N)] [depth]\n", argv[0]);
    return 2;
  }
  const bench::Workload work(argc - 1, argv + 1);
  const Context ctx(work.params());
  const Encoder encoder(ctx);
  Prng prng;

  const SecretKey sk = generate_secret_key(ctx, prng);
  const PublicKey pk = generate_public_key(ctx, sk, prng);
  const KeySwitchKey relin_key = generate_relinearization_key(ctx, sk, prng);
  const GaloisKeys keys = generate_galois_keys(ctx, sk, work.steps(ctx), false, prng);
  const std::size_t limbs = ctx.max_limbs();
  const LinearLayer layer1 = encode_linear(ctx, encoder, work.weights1, work.bias1, limbs);
  const LinearLayer layer2 = encode_linear(ctx, encoder, work.weights2, work.bias2, limbs - 2);
  const Plaintext input = encoder.encode(pack_input(ctx, layer1.plan, work.input));
  const Ciphertext x = encrypt(ctx, pk, input, prng);
  std::vector<int> baby;
  for (std::size_t b = 1; b < layer1.plan.baby_steps; ++b) baby.push_back(static_cast<int>(b));

  const auto print_keys = [&] {
    bench::print_keys(ctx.n(), limbs, limbs, 1, ctx.log2_q(ctx.total_limbs()));
  };

  Ciphertext output;
  if (use_gpu) {
    const gpu::Engine engine(ctx);
    std::printf("# mini-ckks on %s\n", engine.device().c_str());
    print_keys();
    const gpu::SwitchKey gpu_relin_key = engine.upload(relin_key);
    const gpu::GaloisKeys gpu_keys = engine.upload(keys);
    gpu::LinearLayer gpu_layer1 = engine.upload(layer1), gpu_layer2 = engine.upload(layer2);
    const gpu::Ciphertext gx = engine.upload(x);
    const auto time = [&](const char* name, auto operation) {
      bench::time(name, [&] {
        const auto result = operation();
        engine.wait();
      });
    };
    const auto network = [&] {
      const gpu::Ciphertext hidden = engine.apply_linear(gpu_layer1, gx, gpu_keys);
      return engine.apply_linear(gpu_layer2, engine.square(hidden, gpu_relin_key), gpu_keys);
    };
    const gpu::Ciphertext activated =
        engine.square(engine.apply_linear(gpu_layer1, gx, gpu_keys), gpu_relin_key);
    time("rotation", [&] { return engine.rotate(gx, 1, gpu_keys); });
    time("rotations of one ciphertext by 1 to 7",
         [&] { return engine.rotate_many(gx, baby, gpu_keys); });
    time("x^2", [&] { return engine.square(gx, gpu_relin_key); });
    time("linear layer 784 -> 64", [&] { return engine.apply_linear(gpu_layer1, gx, gpu_keys); });
    time("linear layer 64 -> 10",
         [&] { return engine.apply_linear(gpu_layer2, activated, gpu_keys); });
    time("whole network", network);
    output = engine.download(network());
  } else {
    std::printf("# mini-ckks on the CPU, 1 thread\n");
    print_keys();
    const auto network = [&] {
      const Ciphertext hidden = apply_linear(ctx, encoder, layer1, x, keys);
      return apply_linear(ctx, encoder, layer2, square(ctx, hidden, relin_key), keys);
    };
    const Ciphertext activated =
        square(ctx, apply_linear(ctx, encoder, layer1, x, keys), relin_key);
    using bench::time;
    time("rotation", [&] { rotate(ctx, x, 1, keys); });
    time("rotations of one ciphertext by 1 to 7", [&] { rotate_many(ctx, x, baby, keys); });
    time("x^2", [&] { square(ctx, x, relin_key); });
    time("linear layer 784 -> 64", [&] { apply_linear(ctx, encoder, layer1, x, keys); });
    time("linear layer 64 -> 10", [&] { apply_linear(ctx, encoder, layer2, activated, keys); });
    time("whole network", [&] { output = network(); });
  }

  std::vector<double> values;
  for (const std::complex<double>& v : encoder.decode(decrypt(ctx, sk, output)))
    values.push_back(v.real());
  return bench::check(values, work.expected());
}
