#include <cmath>
#include <utility>

#include "ckks/gpu.hpp"
#include "kernels.hpp"

namespace ckks::gpu {

struct Engine::Impl {
  const Context& ctx;
  Encoder encoder;
  std::string device;
  std::shared_ptr<Modulus[]> q;
  std::shared_ptr<ShoupConstant[]> roots, inv_roots, inv_n, inv_q;
  Tables t;

  explicit Impl(const Context& context) : ctx(context), encoder(context), device(start_device()) {
    if (ctx.max_limbs() > kMaxDigits) throw std::invalid_argument("gpu::Engine: too many primes");
    const std::size_t primes = ctx.total_limbs(), n = ctx.n();

    std::vector<Modulus> moduli;
    std::vector<ShoupConstant> scale_down, inverses;
    roots = allocate<ShoupConstant>(primes * n);
    inv_roots = allocate<ShoupConstant>(primes * n);
    for (std::size_t i = 0; i < primes; ++i) {
      const NttTables& ntt = ctx.ntt(i);
      moduli.push_back(ntt.modulus());
      scale_down.push_back(ntt.inv_n());
      copy_to_device(roots.get() + i * n, ntt.roots().data(), n);
      copy_to_device(inv_roots.get() + i * n, ntt.inv_roots().data(), n);
    }
    for (std::size_t d = 0; d < primes; ++d)
      for (std::size_t i = 0; i < primes; ++i)
        inverses.push_back(d == i ? ShoupConstant()
                                  : ShoupConstant(moduli[i].inv(moduli[d].value()), moduli[i]));
    q = to_device(moduli);
    inv_n = to_device(scale_down);
    inv_q = to_device(inverses);
    t = {ctx.log_n(), static_cast<u32>(primes), q.get(),    roots.get(),
         inv_roots.get(), inv_n.get(),          inv_q.get()};
  }

  template <class T>
  static std::shared_ptr<T[]> to_device(const std::vector<T>& values) {
    std::shared_ptr<T[]> p = allocate<T>(values.size());
    copy_to_device(p.get(), values.data(), values.size());
    return p;
  }

  Memory arrays(std::size_t count) const { return allocate<u64>(count * ctx.n()); }

  // `parts` polynomials of `limbs` limbs each, limb i being modulo prime i.
  static Batch polynomials(u64* data, std::size_t parts, std::size_t limbs) {
    Batch batch;
    batch.data = data;
    batch.repeats = static_cast<u32>(parts);
    batch.stride = static_cast<u32>(limbs);
    for (std::size_t i = 0; i < limbs; ++i) batch.add(i, i);
    return batch;
  }

  // One body(item) per residue of `count` arrays.
  template <class Body>
  void run(std::size_t count, const Body& body) const {
    run_items(count * ctx.n(), body);
  }

  // In place, on every array of the batch.
  void ntt(bool forward, const Batch& batch) const {
    const int inner = std::min(t.log_n, 9), outer = t.log_n - inner;
    if (forward) {
      if (outer > 0) ntt_pass<true>(batch, 0, outer, inner, /*last=*/false);
      ntt_pass<true>(batch, outer, inner, inner, /*last=*/true);
    } else {
      ntt_pass<false>(batch, outer, inner, inner, /*last=*/outer == 0);
      if (outer > 0) ntt_pass<false>(batch, 0, outer, inner, /*last=*/true);
    }
  }
  template <bool kForward>
  void ntt_pass(const Batch& batch, int first, int stages, int block_log, bool last) const {
    const NttPass<kForward> pass{t, batch, first, stages, block_log, last};
    run_blocks(batch.count() << (t.log_n - block_log), u32{1} << (block_log - 1),
               std::size_t{1} << block_log, pass);
  }

  // Divides `parts` values by the prime of their last limb, which is prime
  // number `dropped`, and removes that limb. See divide_by_prime() in poly.cpp.
  Memory divide_by_last(u64* x, std::size_t parts, std::size_t limbs_before,
                        std::size_t dropped) const {
    const std::size_t limbs = limbs_before - 1;
    const Memory last = arrays(parts), r = arrays(parts * limbs), out = arrays(parts * limbs);

    Batch last_of_x, last_copy;
    last_of_x.data = x;
    last_copy.data = last.get();
    last_of_x.repeats = last_copy.repeats = static_cast<u32>(parts);
    last_of_x.stride = static_cast<u32>(limbs_before);
    last_copy.stride = 1;
    last_of_x.add(limbs, dropped);
    last_copy.add(0, dropped);
    run(parts, CopyArrays{t, last_of_x, last_copy});
    ntt(false, last_copy);

    // Every limb of r is computed from the same array.
    Batch source = last_copy;
    for (std::size_t i = 1; i < limbs; ++i) source.add(0, dropped);
    const Batch remainder = polynomials(r.get(), parts, limbs);
    run(parts * limbs, ConvertCentered{t, source, remainder});
    ntt(true, remainder);

    run(parts * limbs, SubtractAndDivide{t, x, r.get(), out.get(), static_cast<u32>(limbs),
                                         static_cast<u32>(dropped)});
    return out;
  }

  // The digits of one polynomial, as in ckks::decompose(): [digit][limbs + 1][N].
  Memory decompose(u64* c, std::size_t limbs) const {
    const std::size_t special = ctx.max_limbs();
    const Memory coefficients = arrays(limbs), digits = arrays(limbs * (limbs + 1));
    const Batch c_batch = polynomials(c, 1, limbs);
    const Batch coefficient_batch = polynomials(coefficients.get(), 1, limbs);
    run(limbs, CopyArrays{t, c_batch, coefficient_batch});
    ntt(false, coefficient_batch);

    Batch source, converted, unchanged;
    source.data = coefficients.get();
    converted.data = unchanged.data = digits.get();
    for (std::size_t j = 0; j < limbs; ++j)
      for (std::size_t i = 0; i <= limbs; ++i) {
        const std::size_t slot = j * (limbs + 1) + i;
        if (i == j) {  // modulo q_j itself, the digit is the limb of c
          unchanged.add(slot, i);
        } else {
          source.add(j, j);
          converted.add(slot, i < limbs ? i : special);
        }
      }
    run(converted.count(), ConvertCentered{t, source, converted});
    ntt(true, converted);
    run(limbs, CopyArrays{t, c_batch, unchanged});
    return digits;
  }

  Memory switch_key(const Memory& digits, std::size_t limbs, const SwitchKey& key) const {
    const Memory sum = arrays(2 * (limbs + 1));
    run(2 * (limbs + 1), DigitsTimesKey{t, digits.get(), key.data.get(), sum.get(),
                                        static_cast<u32>(limbs)});
    return divide_by_last(sum.get(), 2, limbs + 1, ctx.max_limbs());
  }

  // Writes the rotation of a two-part ciphertext to `out`. `digits` are those of
  // its second part.
  void rotate(const u64* ct, const Memory& digits, std::size_t limbs, int steps,
              const GaloisKeys& keys, u64* out) const {
    const u64 g = rotation_element(ctx, steps);
    const auto key = keys.find(g);
    if (key == keys.end())
      throw std::invalid_argument("gpu: no key for a rotation by " + std::to_string(steps));
    const Memory switched = switch_key(digits, limbs, key->second);
    run(2 * limbs, AddAndPermute{t, switched.get(), ct, out, static_cast<u32>(limbs),
                                 static_cast<u32>(g)});
  }

  // Adds to `ct` its own rotation, or that of another ciphertext.
  void add_rotation(u64* ct, u64* rotated, std::size_t limbs, int steps,
                    const GaloisKeys& keys) const {
    const Memory digits = decompose(rotated + t.offset(limbs), limbs), result = arrays(2 * limbs);
    rotate(rotated, digits, limbs, steps, keys, result.get());
    run(2 * limbs, AddInto{t, ct, result.get(), static_cast<u32>(limbs)});
  }

  void check_ciphertext(const Ciphertext& ct, std::size_t parts) const {
    if (ct.parts != parts || ct.limbs == 0 || ct.limbs > ctx.max_limbs() || !ct.ntt_form)
      throw std::invalid_argument("gpu: unexpected kind of ciphertext");
  }
  void check_scale(double scale, std::size_t limbs) const {
    if (std::log2(scale) >= ctx.log2_q(limbs))
      throw std::invalid_argument("gpu: the scale exceeds the modulus; rescale first");
  }
  double last_prime(std::size_t limbs) const {
    return static_cast<double>(ctx.modulus(limbs - 1).value());
  }

  Ciphertext transformed(const Ciphertext& ct, bool forward) const {
    if (ct.ntt_form == forward) throw std::invalid_argument("gpu: already in this form");
    Ciphertext out = ct;
    out.data = arrays(ct.parts * ct.limbs);
    out.ntt_form = forward;
    const Batch batch = polynomials(out.data.get(), ct.parts, ct.limbs);
    run(batch.count(), CopyArrays{t, polynomials(ct.data.get(), ct.parts, ct.limbs), batch});
    ntt(forward, batch);
    return out;
  }
};

Engine::Engine(const Context& ctx) : impl_(std::make_unique<Impl>(ctx)) {}
Engine::~Engine() = default;

std::string Engine::device() const { return impl_->device; }
void Engine::wait() const { wait_for_device(); }

Ciphertext Engine::upload(const ckks::Ciphertext& ct) const {
  const std::size_t n = impl_->ctx.n(), limbs = ct.limbs();
  if (limbs > impl_->ctx.total_limbs()) throw std::invalid_argument("gpu: too many limbs");
  Ciphertext out{impl_->arrays(ct.parts.size() * limbs), ct.parts.size(), limbs,
                 ct.parts[0].ntt_form(), ct.scale};
  for (std::size_t k = 0; k < ct.parts.size(); ++k) {
    const RnsPoly& part = ct.parts[k];
    if (part.n() != n || part.limbs() != limbs || part.ntt_form() != out.ntt_form)
      throw std::invalid_argument("gpu: the parts of the ciphertext do not match");
    copy_to_device(out.data.get() + k * limbs * n, part.limb(0), limbs * n);
  }
  return out;
}

ckks::Ciphertext Engine::download(const Ciphertext& ct) const {
  const std::size_t n = impl_->ctx.n();
  ckks::Ciphertext out;
  out.scale = ct.scale;
  out.parts.assign(ct.parts, RnsPoly(n, ct.limbs, ct.ntt_form));
  for (std::size_t k = 0; k < ct.parts; ++k)
    copy_from_device(out.parts[k].limb(0), ct.data.get() + k * ct.limbs * n, ct.limbs * n);
  return out;
}

SwitchKey Engine::upload(const KeySwitchKey& key) const {
  const Context& ctx = impl_->ctx;
  const std::size_t digits = ctx.max_limbs(), size = ctx.total_limbs() * ctx.n();
  SwitchKey out{impl_->arrays(2 * digits * ctx.total_limbs())};
  u64* to = out.data.get();
  for (const std::vector<RnsPoly>* half : {&key.b, &key.a}) {
    if (!ctx.has_special_prime() || half->size() != digits)
      throw std::invalid_argument("gpu: the key does not match the context");
    for (const RnsPoly& p : *half) {
      if (p.n() != ctx.n() || p.limbs() != ctx.total_limbs())
        throw std::invalid_argument("gpu: the key does not match the context");
      copy_to_device(to, p.limb(0), size);
      to += size;
    }
  }
  return out;
}

GaloisKeys Engine::upload(const ckks::GaloisKeys& keys) const {
  GaloisKeys out;
  for (const auto& [g, key] : keys) out.emplace(g, upload(key));
  return out;
}

LinearLayer Engine::upload(const ckks::LinearLayer& layer) const {
  const std::size_t size = layer.limbs * impl_->ctx.n();
  LinearLayer out;
  out.plan = layer.plan;
  out.limbs = layer.limbs;
  out.weight_scale = layer.diagonals.at(0).scale;
  out.bias = layer.bias;
  out.diagonals = impl_->arrays(layer.diagonals.size() * layer.limbs);
  for (std::size_t d = 0; d < layer.diagonals.size(); ++d)
    copy_to_device(out.diagonals.get() + d * size, layer.diagonals[d].poly.limb(0), size);
  return out;
}

Ciphertext Engine::to_ntt(const Ciphertext& ct) const { return impl_->transformed(ct, true); }
Ciphertext Engine::from_ntt(const Ciphertext& ct) const { return impl_->transformed(ct, false); }

Ciphertext Engine::rescale(const Ciphertext& ct) const {
  impl_->check_ciphertext(ct, ct.parts);
  if (ct.limbs < 2) throw std::invalid_argument("gpu: only one limb left");
  return {impl_->divide_by_last(ct.data.get(), ct.parts, ct.limbs, ct.limbs - 1), ct.parts,
          ct.limbs - 1, true, ct.scale / impl_->last_prime(ct.limbs)};
}

std::vector<Ciphertext> Engine::rotate_many(const Ciphertext& ct, const std::vector<int>& steps,
                                            const GaloisKeys& keys) const {
  impl_->check_ciphertext(ct, 2);
  Memory digits;
  std::vector<Ciphertext> out;
  for (int k : steps) {
    out.push_back(ct);
    if (rotation_element(impl_->ctx, k) == 1) continue;
    if (!digits)
      digits = impl_->decompose(ct.data.get() + impl_->t.offset(ct.limbs), ct.limbs);
    out.back().data = impl_->arrays(2 * ct.limbs);
    impl_->rotate(ct.data.get(), digits, ct.limbs, k, keys, out.back().data.get());
  }
  return out;
}

Ciphertext Engine::rotate(const Ciphertext& ct, int steps, const GaloisKeys& keys) const {
  return rotate_many(ct, {steps}, keys)[0];
}

Ciphertext Engine::square(const Ciphertext& ct, const SwitchKey& relin_key) const {
  const Impl& gpu = *impl_;
  gpu.check_ciphertext(ct, 2);
  const std::size_t limbs = ct.limbs;
  if (limbs < 2) throw std::invalid_argument("gpu: only one limb left");
  const double scale = ct.scale * ct.scale;
  gpu.check_scale(scale, limbs);

  const Memory product = gpu.arrays(3 * limbs);
  gpu.run(limbs, Square{gpu.t, ct.data.get(), product.get(), static_cast<u32>(limbs)});
  const Memory digits = gpu.decompose(product.get() + gpu.t.offset(2 * limbs), limbs);
  const Memory sum = gpu.switch_key(digits, limbs, relin_key);
  gpu.run(2 * limbs, AddInto{gpu.t, sum.get(), product.get(), static_cast<u32>(limbs)});
  return rescale({sum, 2, limbs, true, scale});
}

Ciphertext Engine::apply_linear(LinearLayer& layer, const Ciphertext& ct,
                                const GaloisKeys& keys) const {
  const Impl& gpu = *impl_;
  gpu.check_ciphertext(ct, 2);
  if (ct.limbs != layer.limbs)
    throw std::invalid_argument("gpu: the layer was encoded for another level");
  const MatrixPlan& plan = layer.plan;
  const std::size_t limbs = ct.limbs, size = gpu.t.offset(2 * limbs);
  const double scale = ct.scale * layer.weight_scale;
  gpu.check_scale(scale, limbs);

  // The rotations by each baby step, one after the other.
  const Memory rotated = gpu.arrays(plan.baby_steps * 2 * limbs);
  gpu.run(2 * limbs, CopyArrays{gpu.t, Impl::polynomials(ct.data.get(), 2, limbs),
                                Impl::polynomials(rotated.get(), 2, limbs)});
  if (plan.baby_steps > 1) {
    const Memory digits = gpu.decompose(ct.data.get() + gpu.t.offset(limbs), limbs);
    for (std::size_t b = 1; b < plan.baby_steps; ++b)
      gpu.rotate(ct.data.get(), digits, limbs, static_cast<int>(b), keys,
                 rotated.get() + b * size);
  }

  const Memory groups = gpu.arrays(plan.giant_steps * 2 * limbs);
  gpu.run(plan.giant_steps * 2 * limbs,
          DiagonalSums{gpu.t, rotated.get(), layer.diagonals.get(), groups.get(),
                       static_cast<u32>(limbs), static_cast<u32>(plan.baby_steps)});
  // Group 0 needs no rotation, so the others are added to it.
  for (std::size_t g = 1; g < plan.giant_steps; ++g)
    gpu.add_rotation(groups.get(), groups.get() + g * size, limbs,
                     static_cast<int>(g * plan.baby_steps), keys);

  Ciphertext y{gpu.divide_by_last(groups.get(), 2, limbs, limbs - 1), 2, limbs - 1, true,
               scale / gpu.last_prime(limbs)};
  for (std::size_t s = plan.output_period; s < plan.input_period; s *= 2)
    gpu.add_rotation(y.data.get(), y.data.get(), y.limbs, static_cast<int>(s), keys);

  if (!layer.bias.empty()) {
    if (!layer.encoded_bias || layer.encoded_bias_scale != y.scale) {
      std::vector<std::complex<double>> bias(gpu.ctx.slots());
      for (std::size_t i = 0; i < bias.size(); ++i) {
        const std::size_t row = i % plan.output_period;
        if (row < layer.bias.size()) bias[i] = layer.bias[row];
      }
      const Plaintext encoded = gpu.encoder.encode(bias, y.scale, y.limbs);
      layer.encoded_bias = gpu.arrays(y.limbs);
      copy_to_device(layer.encoded_bias.get(), encoded.poly.limb(0), y.limbs * gpu.ctx.n());
      layer.encoded_bias_scale = y.scale;
    }
    gpu.run(y.limbs, AddInto{gpu.t, y.data.get(), layer.encoded_bias.get(),
                             static_cast<u32>(y.limbs)});
  }
  return y;
}

}  // namespace ckks::gpu
