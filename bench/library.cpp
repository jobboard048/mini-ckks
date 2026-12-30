// Times OpenFHE on the CPU, or FIDESlib on the GPU if FIDESLIB is defined. See
// workload.hpp. FIDESlib copies OpenFHE's programming interface, so both run the
// same code except where the comments say so.
//
// Usage: bench_<library> [log2(N)] [depth] [digits]
//
// mini-ckks always has one digit per prime. These libraries can also put several
// primes in one digit, which is faster when there are many primes.
#include <any>
#include <memory>

#include "workload.hpp"

#include <omp.h>
#include <openfhe.h>
#ifdef FIDESLIB
#include <fideslib.hpp>
namespace lib = fideslib;
#else
namespace lib = lbcrypto;
#endif

namespace {

using Context = lib::CryptoContext<lib::DCRTPoly>;
using Ciphertext = lib::Ciphertext<lib::DCRTPoly>;

struct Layer {
  ckks::MatrixPlan plan;
  std::vector<lib::Plaintext> diagonals;
  lib::Plaintext bias;
};

void wait([[maybe_unused]] const Context& cc) {
#ifdef FIDESLIB
  cc->Synchronize();
#endif
}

// Prints the parameters that the library really chose.
void print_keys(const Context& cc) {
#ifdef FIDESLIB
  // FIDESlib keeps an OpenFHE context, and copies its parameters to the GPU.
  const auto& cpu =
      std::any_cast<const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(cc->cpu);
#else
  const Context& cpu = cc;
#endif
  const auto params =
      std::dynamic_pointer_cast<lbcrypto::CryptoParametersCKKSRNS>(cpu->GetCryptoParameters());
  bench::print_keys(cpu->GetRingDimension(), params->GetElementParams()->GetParams().size(),
                    params->GetNumPartQ(), params->GetParamsP()->GetParams().size(),
                    static_cast<double>(params->GetParamsQP()->GetModulus().GetMSB()));
}

// Rotations of one ciphertext, which share the first half of the work.
std::vector<Ciphertext> rotate_many(const Context& cc, const Ciphertext& x,
                                    const std::vector<int>& steps) {
  const std::uint32_t m = 2 * cc->GetRingDimension();
  const auto digits = cc->EvalFastRotationPrecompute(x);
#ifdef FIDESLIB
  return cc->EvalFastRotation(x, steps, m, digits);  // all of them at once
#else
  std::vector<Ciphertext> out;
  for (int s : steps) out.push_back(cc->EvalFastRotation(x, s, m, digits));
  return out;
#endif
}

Ciphertext square(const Context& cc, const Ciphertext& x) {
  Ciphertext y = cc->EvalSquare(x);
  cc->RescaleInPlace(y);
  return y;
}

// The part of a linear layer that comes after the sum of the diagonals.
void finish_linear(const Context& cc, Layer& layer, Ciphertext& y) {
  cc->RescaleInPlace(y);
  for (std::size_t s = layer.plan.output_period; s < layer.plan.input_period; s *= 2)
    cc->EvalAddInPlace(y, cc->EvalRotate(y, static_cast<int>(s)));
  cc->EvalAddInPlace(y, layer.bias);
}

// The same algorithm as ckks::apply_linear().
Ciphertext apply_linear(const Context& cc, Layer& layer, const Ciphertext& x) {
  const std::size_t baby_steps = layer.plan.baby_steps;
  std::vector<int> baby;
  for (std::size_t b = 1; b < baby_steps; ++b) baby.push_back(static_cast<int>(b));
  const std::vector<Ciphertext> rotated = rotate_many(cc, x, baby);

  Ciphertext sum;
  for (std::size_t g = 0; g < layer.plan.giant_steps; ++g) {
    lib::Plaintext* diagonals = &layer.diagonals[g * baby_steps];
    Ciphertext group = cc->EvalMult(x, diagonals[0]);
    for (std::size_t b = 1; b < baby_steps; ++b)
      cc->EvalAddInPlace(group, cc->EvalMult(rotated[b - 1], diagonals[b]));
    if (g == 0)
      sum = group;
    else
      cc->EvalAddInPlace(sum, cc->EvalRotate(group, static_cast<int>(g * baby_steps)));
  }
  finish_linear(cc, layer, sum);
  return sum;
}

#ifdef FIDESLIB
// FIDESlib also has its own function for this kind of sum. It rotates group
// number j by (giant_steps - j) * baby_steps, so it needs other diagonals. The
// keys are the same.
std::size_t giant_rotation(const ckks::MatrixPlan& plan, std::size_t group) {
  return (plan.giant_steps - group) * plan.baby_steps;
}
Ciphertext apply_linear_builtin(const Context& cc, Layer& layer, const Ciphertext& x) {
  std::vector<int> baby;
  for (std::size_t b = 0; b < layer.plan.baby_steps; ++b) baby.push_back(static_cast<int>(b));
  Ciphertext y = std::make_shared<lib::CiphertextImpl<lib::DCRTPoly>>(*x);
  const int giant_steps = static_cast<int>(layer.plan.giant_steps);
  const int baby_steps = static_cast<int>(layer.plan.baby_steps);
  cc->ConvolutionTransformInPlace(y, giant_steps, baby_steps, layer.diagonals, baby, baby_steps);
  finish_linear(cc, layer, y);
  return y;
}
#endif

}  // namespace

int main(int argc, char** argv) {
  const bench::Workload work(argc, argv);
  const ckks::Context shape(work.params());  // to lay out the matrices

  lib::CCParams<lib::CryptoContextCKKSRNS> params;
  params.SetRingDim(std::uint32_t{1} << work.log_n);
  params.SetSecurityLevel(lib::HEStd_128_classic);
  params.SetMultiplicativeDepth(static_cast<std::uint32_t>(work.depth));
  params.SetFirstModSize(bench::kFirstPrimeBits);
  params.SetScalingModSize(bench::kScaleBits);
  params.SetScalingTechnique(lib::FIXEDMANUAL);
  params.SetKeySwitchTechnique(lib::HYBRID);
  const int digits = argc > 3 ? std::atoi(argv[3]) : work.depth + 1;
  params.SetNumLargeDigits(static_cast<std::uint32_t>(digits));
#ifdef FIDESLIB
  params.SetDevices({0});
#endif
  const Context cc = lib::GenCryptoContext(params);
  for (auto feature : {lib::PKE, lib::KEYSWITCH, lib::LEVELEDSHE}) cc->Enable(feature);
  const auto keys = cc->KeyGen();
  cc->EvalMultKeyGen(keys.secretKey);
  cc->EvalRotateKeyGen(keys.secretKey, work.steps(shape));
#ifdef FIDESLIB
  cc->LoadContext(keys.publicKey);
  std::printf("# FIDESlib, %d digits\n", digits);
#else
  std::printf("# OpenFHE, %d digits, CPU threads: %d\n", digits, omp_get_max_threads());
#endif
  print_keys(cc);

  const auto encode = [&](const std::vector<std::complex<double>>& slots, std::uint32_t level) {
    return cc->MakeCKKSPackedPlaintext(slots, 1, level);
  };
  // `giant` gives the rotation of each group of diagonals.
  const auto encode_layer = [&](const ckks::Matrix& weights, const std::vector<double>& bias,
                                std::uint32_t level, auto giant) {
    Layer layer{ckks::plan_matrix(shape, weights.rows, weights.cols), {}, {}};
    for (std::size_t g = 0; g < layer.plan.giant_steps; ++g)
      for (std::size_t b = 0; b < layer.plan.baby_steps; ++b)
        layer.diagonals.push_back(
            encode(ckks::matrix_diagonal(shape, layer.plan, weights, giant(layer.plan, g), b),
                   level));
    std::vector<std::complex<double>> slots(shape.slots());
    for (std::size_t i = 0; i < slots.size(); ++i)
      if (i % layer.plan.output_period < bias.size()) slots[i] = bias[i % layer.plan.output_period];
    layer.bias = encode(slots, level + 1);
    return layer;
  };
  const auto usual = [](const ckks::MatrixPlan& plan, std::size_t g) {
    return g * plan.baby_steps;
  };
  Layer layer1 = encode_layer(work.weights1, work.bias1, 0, usual);
  Layer layer2 = encode_layer(work.weights2, work.bias2, 2, usual);
  lib::Plaintext input = encode(ckks::pack_input(shape, layer1.plan, work.input), 0);
  Ciphertext x = cc->Encrypt(keys.publicKey, input);

  const auto time = [&](const std::string& name, auto operation) {
    bench::time(name.c_str(), [&] {
      const auto result = operation();
      wait(cc);
    });
  };
  time("rotation", [&] { return cc->EvalRotate(x, 1); });
  time("rotations of one ciphertext by 1 to 7",
       [&] { return rotate_many(cc, x, {1, 2, 3, 4, 5, 6, 7}); });
  time("x^2", [&] { return square(cc, x); });

  int status = 0;
  const auto time_network = [&](const std::string& suffix, auto linear, Layer& first,
                                Layer& second) {
    const Ciphertext activated = square(cc, linear(cc, first, x));
    time("linear layer 784 -> 64" + suffix, [&] { return linear(cc, first, x); });
    time("linear layer 64 -> 10" + suffix, [&] { return linear(cc, second, activated); });
    const auto network = [&] { return linear(cc, second, square(cc, linear(cc, first, x))); };
    time("whole network" + suffix, network);
    Ciphertext output = network();
    lib::Plaintext decrypted;
    cc->Decrypt(keys.secretKey, output, &decrypted);
    decrypted->SetLength(work.weights2.rows);
    status |= bench::check(decrypted->GetRealPackedValue(), work.expected());
  };
  time_network("", apply_linear, layer1, layer2);
#ifdef FIDESLIB
  Layer builtin1 = encode_layer(work.weights1, work.bias1, 0, giant_rotation);
  Layer builtin2 = encode_layer(work.weights2, work.bias2, 2, giant_rotation);
  time_network(", FIDESlib's own function", apply_linear_builtin, builtin1, builtin2);
#endif
  return status;
}
