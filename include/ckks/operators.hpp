// Neural network operators on encrypted vectors: matrix-vector product and
// polynomial activation.
//
// A vector of length n is stored periodically: with a period p >= n, slot i
// holds entry i mod p, or zero if there is none. Rotating all N/2 slots then
// rotates the vector itself, which is what the matrix product relies on.
#pragma once

#include <cstddef>
#include <vector>

#include "ckks/encoder.hpp"
#include "ckks/keyswitch.hpp"

namespace ckks {

struct Matrix {
  std::size_t rows = 0, cols = 0;
  std::vector<double> values;  // row by row

  double at(std::size_t r, std::size_t c) const { return values[r * cols + c]; }
};

// How a product with a rows x cols matrix is computed. It depends only on the
// shape, so a client can prepare rotation keys without seeing the weights.
//
// Let R be output_period and C input_period, powers of two with R <= C. The
// matrix, padded with zeros to R x C, has R "diagonals" of length C, and
//
//   y_i = sum over d < R of diagonal_d[i] * x[i + d],   diagonal_d[i] = M[i mod R][i + d]
//
// gives in slots i, i + R, i + 2R, ... the partial sums of row i mod R over
// consecutive blocks of R columns. Adding them up takes log2(C/R) rotations.
//
// The R - 1 rotations of x are reduced to about 2*sqrt(R) by writing
// d = giant*g + b ("baby-step giant-step"): x is rotated by each b only, and
// each group of diagonals with the same g is rotated once, after summing.
struct MatrixPlan {
  std::size_t rows = 0, cols = 0;
  std::size_t input_period = 0, output_period = 0;
  std::size_t baby_steps = 0, giant_steps = 0;  // their product is output_period
};

MatrixPlan plan_matrix(const Context& ctx, std::size_t rows, std::size_t cols);

// The rotations that apply_linear() needs keys for.
std::vector<int> rotation_steps(const MatrixPlan& plan);

// Lays out a vector of length plan.cols in the slots, ready to be encoded.
std::vector<std::complex<double>> pack_input(const Context& ctx, const MatrixPlan& plan,
                                             const std::vector<double>& x);

// Diagonal number giant + baby of the padded matrix, as the plan needs it: the
// slots to multiply with x rotated by `baby`, before a rotation by `giant`.
std::vector<std::complex<double>> matrix_diagonal(const Context& ctx, const MatrixPlan& plan,
                                                  const Matrix& weights, std::size_t giant,
                                                  std::size_t baby);

// The map x -> weights*x + bias, encoded for ciphertexts with `limbs` limbs.
struct LinearLayer {
  MatrixPlan plan;
  std::size_t limbs = 0;
  std::vector<Plaintext> diagonals;
  std::vector<double> bias;  // empty for none
};

LinearLayer encode_linear(const Context& ctx, const Encoder& encoder, const Matrix& weights,
                          const std::vector<double>& bias, std::size_t limbs);

// Applies the layer. Uses one level and leaves the scale unchanged. The result
// is periodic with period plan.output_period, which is a valid input for a
// layer with plan.rows columns.
Ciphertext apply_linear(const Context& ctx, const Encoder& encoder, const LinearLayer& layer,
                        const Ciphertext& x, const GaloisKeys& keys);

// The activation x^2. Uses one level.
Ciphertext square(const Context& ctx, const Ciphertext& x, const KeySwitchKey& relin_key);

// Any polynomial c[0] + c[1]*x + ... + c[d]*x^d, applied to every slot. Uses
// ceil(log2(d)) + 1 levels: the extra one is for the coefficients. Between two
// linear layers, a quadratic can use square() instead, since completing the
// square moves its coefficients into the weights and biases around it.
Ciphertext evaluate_polynomial(const Context& ctx, const Ciphertext& x,
                               const std::vector<double>& coefficients,
                               const KeySwitchKey& relin_key);

}  // namespace ckks
