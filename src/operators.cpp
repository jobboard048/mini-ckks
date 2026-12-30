#include "ckks/operators.hpp"

#include <algorithm>
#include <bit>
#include <functional>
#include <map>

namespace ckks {

MatrixPlan plan_matrix(const Context& ctx, std::size_t rows, std::size_t cols) {
  if (rows == 0 || cols == 0 || rows > ctx.slots() || cols > ctx.slots())
    throw std::invalid_argument("plan_matrix: each dimension must be in [1, N/2]");
  MatrixPlan plan;
  plan.rows = rows;
  plan.cols = cols;
  plan.output_period = std::bit_ceil(rows);
  plan.input_period = std::max(std::bit_ceil(cols), plan.output_period);
  // Baby steps share their digits, so they get the larger half.
  const int log_diagonals = std::countr_zero(plan.output_period);
  plan.baby_steps = std::size_t{1} << ((log_diagonals + 1) / 2);
  plan.giant_steps = plan.output_period / plan.baby_steps;
  return plan;
}

std::vector<int> rotation_steps(const MatrixPlan& plan) {
  std::vector<int> steps;
  for (std::size_t b = 1; b < plan.baby_steps; ++b) steps.push_back(static_cast<int>(b));
  for (std::size_t g = 1; g < plan.giant_steps; ++g)
    steps.push_back(static_cast<int>(g * plan.baby_steps));
  for (std::size_t s = plan.output_period; s < plan.input_period; s *= 2)
    steps.push_back(static_cast<int>(s));
  return steps;
}

std::vector<std::complex<double>> pack_input(const Context& ctx, const MatrixPlan& plan,
                                             const std::vector<double>& x) {
  if (x.size() != plan.cols) throw std::invalid_argument("pack_input: wrong vector length");
  std::vector<std::complex<double>> v(ctx.slots());
  for (std::size_t i = 0; i < v.size(); ++i)
    if (i % plan.input_period < x.size()) v[i] = x[i % plan.input_period];
  return v;
}

std::vector<std::complex<double>> matrix_diagonal(const Context& ctx, const MatrixPlan& plan,
                                                  const Matrix& weights, std::size_t giant,
                                                  std::size_t baby) {
  std::vector<std::complex<double>> diagonal(ctx.slots());
  for (std::size_t i = 0; i < ctx.slots(); ++i) {
    // The rotation by `giant` comes after the product, so the diagonal is
    // stored rotated the other way by the same amount.
    const std::size_t row = (i + ctx.slots() - giant) % plan.output_period;
    const std::size_t col = (i + baby) % plan.input_period;
    if (row < weights.rows && col < weights.cols) diagonal[i] = weights.at(row, col);
  }
  return diagonal;
}

LinearLayer encode_linear(const Context& ctx, const Encoder& encoder, const Matrix& weights,
                          const std::vector<double>& bias, std::size_t limbs) {
  if (weights.values.size() != weights.rows * weights.cols)
    throw std::invalid_argument("encode_linear: wrong number of weights");
  if (!bias.empty() && bias.size() != weights.rows)
    throw std::invalid_argument("encode_linear: wrong bias length");
  if (limbs < 2 || limbs > ctx.max_limbs())
    throw std::invalid_argument("encode_linear: needs at least 2 limbs, one for rescaling");

  LinearLayer layer{plan_matrix(ctx, weights.rows, weights.cols), limbs, {}, bias};
  const MatrixPlan& plan = layer.plan;
  // Rescaling will divide by the last prime. Using that prime as the scale of
  // the weights cancels it out.
  const double scale = static_cast<double>(ctx.modulus(limbs - 1).value());

  for (std::size_t g = 0; g < plan.giant_steps; ++g)
    for (std::size_t b = 0; b < plan.baby_steps; ++b)
      layer.diagonals.push_back(encoder.encode(
          matrix_diagonal(ctx, plan, weights, g * plan.baby_steps, b), scale, limbs));
  return layer;
}

Ciphertext apply_linear(const Context& ctx, const Encoder& encoder, const LinearLayer& layer,
                        const Ciphertext& x, const GaloisKeys& keys) {
  if (x.limbs() != layer.limbs)
    throw std::invalid_argument("apply_linear: the layer was encoded for another level");
  const MatrixPlan& plan = layer.plan;

  std::vector<int> baby(plan.baby_steps);
  for (std::size_t b = 0; b < baby.size(); ++b) baby[b] = static_cast<int>(b);
  const std::vector<Ciphertext> rotated = rotate_many(ctx, x, baby, keys);

  Ciphertext sum;
  for (std::size_t g = 0; g < plan.giant_steps; ++g) {
    const Plaintext* diagonals = &layer.diagonals[g * plan.baby_steps];
    Ciphertext group = multiply_plain(ctx, rotated[0], diagonals[0]);
    for (std::size_t b = 1; b < plan.baby_steps; ++b)
      for (std::size_t k = 0; k < group.parts.size(); ++k)
        mul_add_inplace(ctx, group.parts[k], rotated[b].parts[k], diagonals[b].poly);
    group = rotate(ctx, group, static_cast<int>(g * plan.baby_steps), keys);
    sum = g == 0 ? group : add(ctx, sum, group);
  }

  // Rescaling before the last rotations makes them cheaper: one limb less.
  Ciphertext y = rescale(ctx, sum);
  for (std::size_t s = plan.output_period; s < plan.input_period; s *= 2)
    y = add(ctx, y, rotate(ctx, y, static_cast<int>(s), keys));

  if (!layer.bias.empty()) {
    std::vector<std::complex<double>> bias(ctx.slots());
    for (std::size_t i = 0; i < bias.size(); ++i)
      if (i % plan.output_period < layer.bias.size()) bias[i] = layer.bias[i % plan.output_period];
    y = add_plain(ctx, y, encoder.encode(bias, y.scale, y.limbs()));
  }
  return y;
}

namespace {

// Product of ciphertexts that may be at different levels.
Ciphertext multiply_any(const Context& ctx, const Ciphertext& a, const Ciphertext& b,
                        const KeySwitchKey& relin_key) {
  const std::size_t limbs = std::min(a.limbs(), b.limbs());
  const Ciphertext product = multiply(ctx, drop_to_limbs(a, limbs), drop_to_limbs(b, limbs));
  return rescale(ctx, relinearize(ctx, product, relin_key));
}

}  // namespace

Ciphertext square(const Context& ctx, const Ciphertext& x, const KeySwitchKey& relin_key) {
  return multiply_any(ctx, x, x, relin_key);
}

Ciphertext evaluate_polynomial(const Context& ctx, const Ciphertext& x,
                               const std::vector<double>& coefficients,
                               const KeySwitchKey& relin_key) {
  std::size_t degree = coefficients.size();
  while (degree > 0 && coefficients[degree - 1] == 0) --degree;
  if (degree < 2) throw std::invalid_argument("evaluate_polynomial: the degree must be at least 1");
  --degree;

  // x^k = x^ceil(k/2) * x^floor(k/2) keeps the depth at ceil(log2(k)). Only the
  // powers that are needed get computed, each one once.
  std::map<std::size_t, Ciphertext> powers{{1, x}};
  const std::function<const Ciphertext&(std::size_t)> power =
      [&](std::size_t k) -> const Ciphertext& {
    if (const auto it = powers.find(k); it != powers.end()) return it->second;
    const Ciphertext& a = power((k + 1) / 2);
    const Ciphertext& b = power(k / 2);
    return powers.emplace(k, multiply_any(ctx, a, b, relin_key)).first->second;
  };

  // The highest power is at the lowest level, so the sum takes place there. The
  // powers have slightly different scales. Choosing the scale of each
  // coefficient makes all terms agree, on one that rescales to that of x.
  const std::size_t limbs = power(degree).limbs();
  const double scale = x.scale * static_cast<double>(ctx.modulus(limbs - 1).value());
  Ciphertext sum;
  for (std::size_t k = degree; k >= 1; --k) {
    if (coefficients[k] == 0) continue;
    const Ciphertext low = drop_to_limbs(power(k), limbs);
    const Ciphertext term = multiply_constant(ctx, low, coefficients[k], scale / low.scale);
    sum = k == degree ? term : add(ctx, sum, term);
  }
  return add_constant(ctx, rescale(ctx, sum), coefficients[0]);
}

}  // namespace ckks
