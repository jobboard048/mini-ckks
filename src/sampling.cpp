#include "ckks/sampling.hpp"

#include <bit>
#include <random>

namespace ckks {

ChaChaState chacha20_block(const ChaChaState& input) {
  ChaChaState x = input;
  auto quarter_round = [&x](int a, int b, int c, int d) {
    x[a] += x[b]; x[d] = std::rotl(x[d] ^ x[a], 16);
    x[c] += x[d]; x[b] = std::rotl(x[b] ^ x[c], 12);
    x[a] += x[b]; x[d] = std::rotl(x[d] ^ x[a], 8);
    x[c] += x[d]; x[b] = std::rotl(x[b] ^ x[c], 7);
  };
  for (int round = 0; round < 10; ++round) {
    quarter_round(0, 4, 8, 12);
    quarter_round(1, 5, 9, 13);
    quarter_round(2, 6, 10, 14);
    quarter_round(3, 7, 11, 15);
    quarter_round(0, 5, 10, 15);
    quarter_round(1, 6, 11, 12);
    quarter_round(2, 7, 8, 13);
    quarter_round(3, 4, 9, 14);
  }
  for (std::size_t i = 0; i < 16; ++i) x[i] += input[i];
  return x;
}

namespace {

Prng::Seed system_seed() {
  std::random_device device;  // the kernel's generator or RDRAND with libstdc++
  Prng::Seed seed;
  for (auto& word : seed) word = device();
  return seed;
}

}  // namespace

Prng::Prng() : Prng(system_seed()) {}

Prng::Prng(const Seed& seed) {
  state_ = {0x61707865, 0x3320646e, 0x79622d32, 0x6b206574};
  for (std::size_t i = 0; i < seed.size(); ++i) state_[4 + i] = seed[i];
  // Words 12-13 are a 64-bit block counter; the nonce in 14-15 stays zero
  // because every seed is used for a single stream.
}

u64 Prng::next() {
  if (used_ == 16) {
    block_ = chacha20_block(state_);
    if (++state_[12] == 0) ++state_[13];
    used_ = 0;
  }
  const u64 lo = block_[used_], hi = block_[used_ + 1];
  used_ += 2;
  return lo | (hi << 32);
}

std::vector<i64> sample_ternary(std::size_t n, Prng& prng) {
  std::vector<i64> out;
  out.reserve(n);
  while (out.size() < n) {
    u64 bits = prng.next();
    for (int i = 0; i < 32 && out.size() < n; ++i, bits >>= 2)
      if ((bits & 3) != 3) out.push_back(static_cast<i64>(bits & 3) - 1);
  }
  return out;
}

std::vector<i64> sample_error(std::size_t n, Prng& prng) {
  constexpr u64 kMask = (u64{1} << 21) - 1;
  std::vector<i64> out(n);
  for (i64& v : out) {
    const u64 bits = prng.next();
    v = std::popcount(bits & kMask) - std::popcount((bits >> 21) & kMask);
  }
  return out;
}

RnsPoly sample_uniform(const Context& ctx, std::size_t limbs, Prng& prng) {
  RnsPoly p(ctx.n(), limbs, /*ntt_form=*/true);
  for (std::size_t i = 0; i < limbs; ++i) {
    const u64 q = ctx.modulus(i).value();
    const u64 mask = ~u64{0} >> std::countl_zero(q);
    u64* x = p.limb(i);
    for (std::size_t j = 0; j < ctx.n(); ++j) {
      do x[j] = prng.next() & mask;
      while (x[j] >= q);
    }
  }
  return p;
}

}  // namespace ckks
