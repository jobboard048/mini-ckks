#include <algorithm>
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
    if (ctx.log_n() < kMinLogN) throw std::invalid_argument("gpu::Engine: N is too small");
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

  // One body(item) per residue of `count` arrays.
  template <class Body>
  void run(std::size_t count, const Body& body) const {
    run_items(count * ctx.n(), body);
  }

  // Runs the two passes of an NTT on `arrays` arrays. See NttPass.
  template <bool kForward, class Job>
  void ntt(std::size_t arrays, const Job& job) const {
    const u32 blocks = static_cast<u32>(arrays << (t.log_n - kBlockLog));
    const std::size_t values = std::size_t{1} << kBlockLog;
    run_blocks(blocks, kNttThreads, values, NttPass<kForward, true, Job>{t, job});
    run_blocks(blocks, kNttThreads, values, NttPass<kForward, false, Job>{t, job});
  }

  // Divides `parts` values of limbs + 1 limbs by the prime of their last limb,
  // which is prime number `dropped`. See SubtractAndDivide.
  template <class Source, class Sink>
  void divide(std::size_t parts, u32 limbs, std::size_t dropped, const Source& source,
              const Sink& sink) const {
    const u32 prime = static_cast<u32>(dropped);
    const Memory last = arrays(parts), work = arrays(parts * limbs);
    ntt<false>(parts, LastLimb<Source>{t, source, last.get(), limbs, prime});
    ntt<true>(parts * limbs, SubtractAndDivide<Source, Sink>{t, source, sink, last.get(),
                                                             work.get(), limbs, prime});
  }

  // Divides the sum of `count` ciphertexts by its last prime.
  Memory rescale(const Ciphertexts& terms, u32 count, std::size_t parts, u32 limbs) const {
    const Memory out = arrays(parts * (limbs - 1));
    divide(parts, limbs - 1, limbs - 1, Sum{t, terms, count, limbs},
           WriteLimbs{t, out.get(), limbs - 1});
    return out;
  }

  // The digits of `count` polynomials that are `stride` arrays apart, stored as
  // [polynomial][digit][limbs + 1][N].
  Memory decompose(const u64* c, std::size_t count, u32 stride, u32 limbs) const {
    const Memory coefficients = arrays(count * limbs);
    const Memory digits = arrays(count * limbs * (limbs + 1));
    ntt<false>(count * limbs, TransformLimbs{t, c, coefficients.get(), limbs, stride});
    ntt<true>(count * limbs * limbs, SpreadDigits{t, coefficients.get(), digits.get(), limbs});
    return digits;
  }

  const u64* find_key(const GaloisKeys& keys, int steps) const {
    const auto key = keys.find(rotation_element(ctx, steps));
    if (key == keys.end())
      throw std::invalid_argument("gpu: no key for a rotation by " + std::to_string(steps));
    return key->second.data.get();
  }

  // Rotates `ct` by each of the steps or, if `separate`, the k-th of several
  // ciphertexts by steps[k]. Adds `other` to the result unless it is null.
  Memory rotate(const u64* ct, bool separate, u32 limbs, const std::vector<int>& steps,
                const GaloisKeys& keys, const u64* other = nullptr) const {
    const std::size_t size = t.offset(2 * limbs), digits_size = limbs * (limbs + 1);
    const Memory out = arrays(steps.size() * 2 * limbs);
    Memory digits;
    for (std::size_t begin = 0; begin < steps.size(); begin += kMaxBatch) {
      const std::size_t count = std::min<std::size_t>(kMaxBatch, steps.size() - begin);
      const u64* from = separate ? ct + begin * size : ct;
      const u64* c1 = from + t.offset(limbs);
      if (separate || !digits) digits = decompose(c1, separate ? count : 1, 2 * limbs, limbs);

      const u32 stride = separate ? 2 * limbs : 0;
      DigitsTimesKey product{t, c1, digits.get(), limbs, stride,
                             separate ? static_cast<u32>(digits_size) : 0, {}};
      FinishRotation finish{t, out.get() + begin * size, from, other, limbs, stride, {}};
      for (std::size_t k = 0; k < count; ++k) {
        product.keys[k] = find_key(keys, steps[begin + k]);
        finish.inverse_g[k] = static_cast<u32>(rotation_element(ctx, -steps[begin + k]));
      }
      divide(2 * count, limbs, ctx.max_limbs(), product, finish);
    }
    return out;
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

  template <bool kForward>
  Ciphertext transformed(const Ciphertext& ct) const {
    if (ct.ntt_form == kForward) throw std::invalid_argument("gpu: already in this form");
    Ciphertext out = ct;
    out.data = arrays(ct.parts * ct.limbs);
    out.ntt_form = kForward;
    const u32 limbs = static_cast<u32>(ct.limbs);
    ntt<kForward>(ct.parts * limbs,
                  TransformLimbs{t, ct.data.get(), out.data.get(), limbs, limbs});
    return out;
  }
};

Engine::Engine(const Context& ctx) : impl_(std::make_unique<Impl>(ctx)) {}
Engine::~Engine() = default;

std::string Engine::device() const { return impl_->device; }
void Engine::wait() const { wait_for_device(); }
std::vector<KernelTime> Engine::profile() const { return read_profile(); }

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

Ciphertext Engine::to_ntt(const Ciphertext& ct) const { return impl_->transformed<true>(ct); }
Ciphertext Engine::from_ntt(const Ciphertext& ct) const { return impl_->transformed<false>(ct); }

Ciphertext Engine::rescale(const Ciphertext& ct) const {
  impl_->check_ciphertext(ct, ct.parts);
  if (ct.limbs < 2) throw std::invalid_argument("gpu: only one limb left");
  return {impl_->rescale({ct.data.get(), nullptr, 0}, 1, ct.parts, static_cast<u32>(ct.limbs)),
          ct.parts, ct.limbs - 1, true, ct.scale / impl_->last_prime(ct.limbs)};
}

std::vector<Ciphertext> Engine::rotate_many(const Ciphertext& ct, const std::vector<int>& steps,
                                            const GaloisKeys& keys) const {
  impl_->check_ciphertext(ct, 2);
  std::vector<int> needed;  // without the rotations that do nothing
  for (int k : steps)
    if (rotation_element(impl_->ctx, k) != 1) needed.push_back(k);
  const Memory rotated =
      impl_->rotate(ct.data.get(), false, static_cast<u32>(ct.limbs), needed, keys);

  std::vector<Ciphertext> out;
  u64* next = rotated.get();
  for (int k : steps) {
    out.push_back(ct);
    if (rotation_element(impl_->ctx, k) == 1) continue;
    out.back().data = Memory(rotated, next);  // keeps all of them alive
    next += impl_->t.offset(2 * ct.limbs);
  }
  return out;
}

Ciphertext Engine::rotate(const Ciphertext& ct, int steps, const GaloisKeys& keys) const {
  return rotate_many(ct, {steps}, keys)[0];
}

Ciphertext Engine::square(const Ciphertext& ct, const SwitchKey& relin_key) const {
  const Impl& gpu = *impl_;
  gpu.check_ciphertext(ct, 2);
  const u32 limbs = static_cast<u32>(ct.limbs);
  if (limbs < 2) throw std::invalid_argument("gpu: only one limb left");
  const double scale = ct.scale * ct.scale;
  gpu.check_scale(scale, limbs);

  const Memory product = gpu.arrays(3 * limbs), sum = gpu.arrays(2 * limbs);
  gpu.run(limbs, Square{gpu.t, ct.data.get(), product.get(), limbs});
  const u64* c2 = product.get() + gpu.t.offset(2 * limbs);
  const Memory digits = gpu.decompose(c2, 1, limbs, limbs);
  // Relinearizing is like rotating by 0, except for the key.
  gpu.divide(2, limbs, gpu.ctx.max_limbs(),
             DigitsTimesKey{gpu.t, c2, digits.get(), limbs, 0, 0, {relin_key.data.get()}},
             FinishRotation{gpu.t, sum.get(), nullptr, product.get(), limbs, 0, {1}});
  return rescale({sum, 2, limbs, true, scale});
}

Ciphertext Engine::apply_linear(LinearLayer& layer, const Ciphertext& ct,
                                const GaloisKeys& keys) const {
  const Impl& gpu = *impl_;
  gpu.check_ciphertext(ct, 2);
  if (ct.limbs != layer.limbs)
    throw std::invalid_argument("gpu: the layer was encoded for another level");
  const MatrixPlan& plan = layer.plan;
  const u32 limbs = static_cast<u32>(ct.limbs), baby_steps = static_cast<u32>(plan.baby_steps),
            giant_steps = static_cast<u32>(plan.giant_steps);
  const std::size_t size = gpu.t.offset(2 * limbs);
  const double scale = ct.scale * layer.weight_scale;
  gpu.check_scale(scale, limbs);

  std::vector<int> baby, giant;
  for (u32 b = 1; b < baby_steps; ++b) baby.push_back(static_cast<int>(b));
  for (u32 g = 1; g < giant_steps; ++g) giant.push_back(static_cast<int>(g * baby_steps));

  const Memory rotated = gpu.rotate(ct.data.get(), false, limbs, baby, keys);
  const Memory groups = gpu.arrays(giant_steps * 2 * limbs);
  const DiagonalSums sums{gpu.t,        {ct.data.get(), rotated.get(), size}, layer.diagonals.get(),
                          groups.get(), limbs,
                          baby_steps,   giant_steps};
  gpu.run(sums.arrays(), sums);
  // Group 0 needs no rotation.
  const Memory shifted = gpu.rotate(groups.get() + size, true, limbs, giant, keys);

  Ciphertext y{gpu.rescale({groups.get(), shifted.get(), size}, giant_steps, 2, limbs), 2,
               limbs - 1, true, scale / gpu.last_prime(limbs)};
  for (std::size_t s = plan.output_period; s < plan.input_period; s *= 2)
    y.data = gpu.rotate(y.data.get(), false, limbs - 1, {static_cast<int>(s)}, keys,
                        /*other=*/y.data.get());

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
    gpu.run(y.limbs, AddInto{gpu.t, y.data.get(), layer.encoded_bias.get()});
  }
  return y;
}

}  // namespace ckks::gpu
