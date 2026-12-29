#include <cmath>
#include <functional>
#include <random>

#include "check.hpp"
#include "ckks/operators.hpp"
#include "slots.hpp"

using namespace ckks;

namespace {

std::vector<double> random_vector(std::size_t n, double bound, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> d(-bound, bound);
  std::vector<double> v(n);
  for (double& x : v) x = d(rng);
  return v;
}

Matrix random_matrix(std::size_t rows, std::size_t cols, double bound, std::mt19937_64& rng) {
  return {rows, cols, random_vector(rows * cols, bound, rng)};
}

// The plaintext reference: weights*x + bias from the definition.
std::vector<double> linear(const Matrix& m, const std::vector<double>& bias,
                           const std::vector<double>& x) {
  std::vector<double> y(m.rows, 0.0);
  for (std::size_t r = 0; r < m.rows; ++r) {
    for (std::size_t c = 0; c < m.cols; ++c) y[r] += m.at(r, c) * x[c];
    if (!bias.empty()) y[r] += bias[r];
  }
  return y;
}

// What every slot should hold for a vector stored with the given period.
Slots periodic(const std::vector<double>& v, std::size_t period, std::size_t slots) {
  Slots out(slots);
  for (std::size_t i = 0; i < slots; ++i)
    if (i % period < v.size()) out[i] = v[i % period];
  return out;
}

struct Party {
  Party(const Params& params, Prng& prng)
      : ctx(params),
        encoder(ctx),
        sk(generate_secret_key(ctx, prng)),
        pk(generate_public_key(ctx, sk, prng)),
        relin_key(generate_relinearization_key(ctx, sk, prng)) {}

  Ciphertext encrypt_slots(const Slots& v, Prng& prng) const {
    return encrypt(ctx, pk, encoder.encode(v), prng);
  }
  Slots decrypt_slots(const Ciphertext& ct) const { return encoder.decode(decrypt(ctx, sk, ct)); }

  Context ctx;
  Encoder encoder;
  SecretKey sk;
  PublicKey pk;
  KeySwitchKey relin_key;
};

// Hoisting must not change a single bit of the result.
void test_hoisting(const Party& p, std::mt19937_64& rng, Prng& prng) {
  const std::vector<int> steps = {1, 2, 3, 0, 5, 6, 7, -4};
  const GaloisKeys keys = generate_galois_keys(p.ctx, p.sk, steps, false, prng);
  const Ciphertext fresh = p.encrypt_slots(random_slots(p.ctx.slots(), rng), prng);
  for (std::size_t limbs = p.ctx.max_limbs(); limbs >= 1; --limbs) {
    const Ciphertext ct = drop_to_limbs(fresh, limbs);
    const std::vector<Ciphertext> hoisted = rotate_many(p.ctx, ct, steps, keys);
    CHECK(hoisted.size() == steps.size());
    for (std::size_t i = 0; i < steps.size(); ++i)
      CHECK(hoisted[i].parts == rotate(p.ctx, ct, steps[i], keys).parts);
  }
}

void test_matrix_shapes(std::mt19937_64& rng, Prng& prng) {
  // A small ring keeps the sweep fast: 1024 slots.
  const Party p(Params{11, {60, 40, 40}, 40, true}, prng);
  const std::size_t slots = p.ctx.slots();
  const std::size_t shapes[][2] = {{1, 1},   {1, 10},   {10, 1},   {2, 2},       {3, 5},
                                   {5, 3},   {16, 16},  {17, 33},  {10, 64},     {100, 30},
                                   {64, 784}, {128, 128}, {2, slots}, {1, slots}, {slots, 1}};
  for (const auto& [rows, cols] : shapes) {
    const bool with_bias = rows % 2 == 0;
    const Matrix m = random_matrix(rows, cols, 1, rng);
    const std::vector<double> x = random_vector(cols, 1, rng);
    const std::vector<double> bias = with_bias ? random_vector(rows, 1, rng) : std::vector<double>{};

    const LinearLayer layer = encode_linear(p.ctx, p.encoder, m, bias, 3);
    const GaloisKeys keys =
        generate_galois_keys(p.ctx, p.sk, rotation_steps(layer.plan), false, prng);
    const Ciphertext cx = p.encrypt_slots(pack_input(p.ctx, layer.plan, x), prng);
    const Ciphertext cy = apply_linear(p.ctx, p.encoder, layer, cx, keys);
    CHECK(cy.limbs() == 2 && cy.parts.size() == 2);
    CHECK(cy.scale == cx.scale);

    // Every slot counts: the result must be periodic, with zeros as padding.
    const Slots expected = periodic(linear(m, bias, x), layer.plan.output_period, slots);
    const double error = max_error(p.decrypt_slots(cy), expected);
    if (!(error < 1e-5)) std::cerr << "shape " << rows << " x " << cols << ":\n";
    CHECK_LT(error, 1e-5);
  }

  const Matrix m = random_matrix(4, 8, 1, rng);
  const LinearLayer layer = encode_linear(p.ctx, p.encoder, m, {}, 3);
  const Ciphertext cx =
      p.encrypt_slots(pack_input(p.ctx, layer.plan, random_vector(8, 1, rng)), prng);
  std::vector<int> steps = rotation_steps(layer.plan);
  CHECK_THROWS(apply_linear(p.ctx, p.encoder, layer, drop_to_limbs(cx, 2),
                            generate_galois_keys(p.ctx, p.sk, steps, false, prng)));
  // rotation_steps() asks for nothing superfluous: removing any key breaks it.
  for (std::size_t i = 0; i < steps.size(); ++i) {
    std::vector<int> fewer = steps;
    fewer.erase(fewer.begin() + static_cast<std::ptrdiff_t>(i));
    CHECK_THROWS(apply_linear(p.ctx, p.encoder, layer, cx,
                              generate_galois_keys(p.ctx, p.sk, fewer, false, prng)));
  }
  CHECK_THROWS(plan_matrix(p.ctx, 1, slots + 1));
  CHECK_THROWS(plan_matrix(p.ctx, 0, 1));
  CHECK_THROWS(encode_linear(p.ctx, p.encoder, m, {1.0}, 3));    // bias of the wrong length
  CHECK_THROWS(encode_linear(p.ctx, p.encoder, m, {}, 1));       // no level left
  CHECK_THROWS(pack_input(p.ctx, layer.plan, {1.0}));
}

void test_polynomials(const Party& p, std::mt19937_64& rng, Prng& prng) {
  const std::vector<double> x = random_vector(p.ctx.slots(), 1.5, rng);
  const Ciphertext cx = p.encrypt_slots(Slots(x.begin(), x.end()), prng);

  const Ciphertext squared = square(p.ctx, cx, p.relin_key);
  CHECK(squared.limbs() == cx.limbs() - 1);
  Slots expected(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) expected[i] = x[i] * x[i];
  CHECK_LT(max_error(p.decrypt_slots(squared), expected), 1e-5);

  const struct {
    std::vector<double> coefficients;
    std::size_t levels;
  } cases[] = {
      {{0.5, -2}, 1},
      {{0.25, 0.5, 0.125}, 2},        // a common stand-in for ReLU
      {{0, 0, 1, 0, 0}, 2},           // trailing zeros do not cost levels
      {{-1, 0.3, 0, 0.7}, 3},
      {{0.1, 0, -0.4, 0, 0.2}, 3},
      {{0, 0, 0, 0, 1}, 3},
  };
  for (const auto& [c, levels] : cases) {
    const Ciphertext y = evaluate_polynomial(p.ctx, cx, c, p.relin_key);
    CHECK(y.limbs() == cx.limbs() - levels);
    CHECK_LT(std::abs(y.scale / cx.scale - 1), 1e-12);
    for (std::size_t i = 0; i < x.size(); ++i) {
      double value = 0;
      for (std::size_t k = c.size(); k-- > 0;) value = value * x[i] + c[k];
      expected[i] = value;
    }
    CHECK_LT(max_error(p.decrypt_slots(y), expected), 1e-5);
  }
  CHECK_THROWS(evaluate_polynomial(p.ctx, cx, {1.0}, p.relin_key));
  CHECK_THROWS(evaluate_polynomial(p.ctx, cx, {0, 0, 0, 0, 0, 1}, p.relin_key));  // too deep
}

// The network of milestone 4, with random weights: 784 -> 64 -> x^2 -> 10.
void test_network(const Party& p, std::mt19937_64& rng, Prng& prng) {
  const Matrix w1 = random_matrix(64, 784, 0.1, rng), w2 = random_matrix(10, 64, 0.5, rng);
  const std::vector<double> b1 = random_vector(64, 0.5, rng), b2 = random_vector(10, 0.5, rng);
  const LinearLayer layer1 = encode_linear(p.ctx, p.encoder, w1, b1, 4);
  const LinearLayer layer2 = encode_linear(p.ctx, p.encoder, w2, b2, 2);

  std::vector<int> steps = rotation_steps(layer1.plan);
  CHECK(steps.size() == 18);
  for (int s : rotation_steps(layer2.plan)) steps.push_back(s);
  const GaloisKeys keys = generate_galois_keys(p.ctx, p.sk, steps, false, prng);
  CHECK(keys.size() == 19);

  std::vector<double> x = random_vector(784, 1, rng);
  for (double& v : x) v = std::abs(v);  // pixels
  const Ciphertext cx = p.encrypt_slots(pack_input(p.ctx, layer1.plan, x), prng);
  const Ciphertext hidden = apply_linear(p.ctx, p.encoder, layer1, cx, keys);
  const Ciphertext activated = square(p.ctx, hidden, p.relin_key);
  const Ciphertext output = apply_linear(p.ctx, p.encoder, layer2, activated, keys);
  CHECK(output.limbs() == 1);

  std::vector<double> plain = linear(w1, b1, x);
  for (double& v : plain) v *= v;
  plain = linear(w2, b2, plain);
  const Slots expected = periodic(plain, layer2.plan.output_period, p.ctx.slots());
  const double error = max_error(p.decrypt_slots(output), expected);
  std::cout << "784-64-10 network: max error " << error << ", outputs up to "
            << std::abs(*std::max_element(plain.begin(), plain.end(),
                                          [](double a, double b) { return std::abs(a) < std::abs(b); }))
            << "\n";
  CHECK_LT(error, 1e-4);
}

}  // namespace

int main() {
  std::mt19937_64 rng(8);
  Prng prng(Prng::Seed{9});
  test_matrix_shapes(rng, prng);
  const Party p(Params{}, prng);
  test_hoisting(p, rng, prng);
  test_polynomials(p, rng, prng);
  test_network(p, rng, prng);
  return report("operators");
}
