// What each GPU thread does.
//
// Launching a kernel costs time, and so does passing data between kernels
// through the GPU's slow global memory. So the simple formulas that come before
// and after an NTT are not kernels of their own: the NTT calls them when it
// reads its input and writes its output. A rotation takes 8 kernels, all NTTs.
//
// Kernels work on many arrays of N residues, stored one after the other. In
// comments, [a][b][N] gives the order in which arrays are stored.
#pragma once

#include "backend.hpp"
#include "ckks/ntt.hpp"

namespace ckks::gpu {

// The context's tables, in GPU memory.
struct Tables {
  int log_n = 0;
  u32 primes = 0;  // how many, special prime included
  const Modulus* q = nullptr;
  const ShoupConstant* roots = nullptr;      // [prime][N]
  const ShoupConstant* inv_roots = nullptr;  // [prime][N]
  const ShoupConstant* inv_n = nullptr;      // [prime]
  const ShoupConstant* inv_q = nullptr;      // [d][prime]: 1/q_d modulo each prime

  CKKS_HD u32 n() const { return u32{1} << log_n; }
  CKKS_HD u32 special() const { return primes - 1; }
  CKKS_HD std::size_t offset(std::size_t array) const { return array << log_n; }
  // Ciphertexts have `limbs` limbs, and possibly one modulo the special prime.
  CKKS_HD u32 prime_of(u32 limb, u32 limbs) const { return limb < limbs ? limb : special(); }
};

// How many key switchings one kernel can do at once.
inline constexpr u32 kMaxBatch = 8;

CKKS_HD inline u32 reverse_bits(u32 x, int bits) {
#ifdef __CUDA_ARCH__
  return __brev(x) >> (32 - bits);  // a single instruction
#else
  return static_cast<u32>(bit_reverse(x, bits));
#endif
}

// ---------------------------------------------------------------- the NTT

inline constexpr int kBlockLog = 9;       // a block of threads transforms 512 values...
inline constexpr u32 kNttThreads = 64;    // ...with 8 per thread
inline constexpr int kMinLogN = kBlockLog + 1;

// Half of the stages of an NTT.
//
// Doing one stage per kernel would read and write all the data in global memory
// log2(N) times. Instead, a block of threads copies 512 values that only
// interact with each other into its fast shared memory, does as many stages as
// it can there, and writes them back. Two such passes are enough: 5 + 9 stages
// for N = 2^14. Inside a block, each thread takes 8 values at a time into
// registers and does 3 stages on them, so threads only wait for each other, and
// access shared memory, every 3 stages.
//
// The "outer" pass does the first log2(N) - 9 stages. They combine values that
// are far apart, so a block takes several adjacent columns of these: the GPU
// reads memory in runs of adjacent words. The "inner" pass does the last 9
// stages, on 512 adjacent values. The inverse transform goes the other way.
//
// A Job says what to transform. For each array:
//   prime(array)                    which prime it is modulo
//   load(array, position)           the input, in [0, q)
//   store(array, position, value)   what to do with the output, in [0, q)
//   scratch(array)                  where to keep it between the two passes
template <bool kForward, bool kFirst, class Job>
struct NttPass {
  static constexpr bool kInner = kForward != kFirst;
  Tables t;
  Job job;

  CKKS_HD int stages() const { return kInner ? kBlockLog : t.log_n - kBlockLog; }
  CKKS_HD int steps() const { return (stages() + 2) / 3; }
  // On the side of the inner pass where a thread combines 8 adjacent values, one
  // more phase lets the accesses to global memory be spread better: adjacent
  // threads then access adjacent words.
  CKKS_HD int phases() const { return steps() + (kInner ? 1 : 0); }

  CKKS_HD void operator()(int phase, u32 block, u32 thread, u64* shared) const {
    const Block b(*this, block);
    if (kInner && phase == (kForward ? steps() : 0)) {
      for (u32 v = thread; v < (u32{1} << kBlockLog); v += kNttThreads) {
        if (kForward)
          write(b, v, shared[v]);
        else
          shared[v] = read(b, v);
      }
      return;
    }
    const int step = kForward ? phase : phases() - 1 - phase;
    const int begin = 3 * step, count = stages() - begin;
    const bool from_memory = phase == 0, to_memory = phase == phases() - 1;
    if (count >= 3)
      butterflies<3>(b, begin, thread, shared, from_memory, to_memory);
    else if (count == 2)
      butterflies<2>(b, begin, thread, shared, from_memory, to_memory);
    else
      butterflies<1>(b, begin, thread, shared, from_memory, to_memory);
  }

 private:
  // Which values a block of threads works on.
  struct Block {
    u32 array, index, prime;
    u64 q;
    CKKS_HD Block(const NttPass& pass, u32 block) {
      const int blocks_log = pass.t.log_n - kBlockLog;  // blocks per array
      array = block >> blocks_log;
      index = block & ((u32{1} << blocks_log) - 1);
      prime = pass.job.prime(array);
      q = pass.t.q[prime].value();
    }
  };

  // Where value number v of the block is in the array.
  CKKS_HD u32 position(const Block& b, u32 v) const {
    if constexpr (kInner) {
      return b.index << kBlockLog | v;
    } else {
      const int column_bits = kBlockLog - stages();
      const u32 column = b.index << column_bits | (v & ((u32{1} << column_bits) - 1));
      return (v >> column_bits) << kBlockLog | column;
    }
  }
  CKKS_HD u64 read(const Block& b, u32 v) const {
    const u32 j = position(b, v);
    return kFirst ? job.load(b.array, j) : job.scratch(b.array)[j];
  }
  CKKS_HD void write(const Block& b, u32 v, u64 value) const {
    const u32 j = position(b, v);
    if constexpr (kFirst)
      job.scratch(b.array)[j] = value;  // not reduced yet
    else
      job.store(b.array, j, kForward ? reduce_4q(value, b.q) : t.inv_n[b.prime].mul(value, b.q));
  }

  // Stages begin, ..., begin + kStages - 1 of this pass. A stage pairs the
  // values of a block whose numbers differ in one bit, the highest one first, so
  // these stages combine groups of 2^kStages values.
  template <int kStages>
  CKKS_HD void butterflies(const Block& b, int begin, u32 thread, u64* shared, bool from_memory,
                           bool to_memory) const {
    constexpr u32 kSize = u32{1} << kStages;
    const int low_bits = kBlockLog - begin - kStages;
    for (u32 group = thread; group < (u32{1} << (kBlockLog - kStages)); group += kNttThreads) {
      const u32 high = group >> low_bits, low = group & ((u32{1} << low_bits) - 1);
      const auto number = [&](u32 k) { return ((high << kStages | k) << low_bits) | low; };
      u64 a[kSize];
      for (u32 k = 0; k < kSize; ++k)
        a[k] = from_memory ? read(b, number(k)) : shared[number(k)];

      for (int i = 0; i < kStages; ++i) {
        const int stage = kForward ? i : kStages - 1 - i;
        const u32 distance = kSize >> (stage + 1);
        // In the notation of ntt.cpp, this is stage m = 2^(outer stages + begin
        // + stage), and this is the root of its first butterfly here.
        const u32 first_group = kInner ? (u32{1} << (t.log_n - kBlockLog)) + b.index : 1;
        const u32 first_root = ((first_group << begin) + high) << stage;
        for (u32 pair = 0; pair < kSize / 2; ++pair) {
          const u32 root = pair / distance, x = 2 * distance * root + pair % distance;
          const std::size_t index = t.offset(b.prime) + first_root + root;
          if constexpr (kForward)
            forward_butterfly(a[x], a[x + distance], t.roots[index], b.q);
          else
            inverse_butterfly(a[x], a[x + distance], t.inv_roots[index], b.q);
        }
      }

      for (u32 k = 0; k < kSize; ++k) {
        if (to_memory)
          write(b, number(k), a[k]);
        else
          shared[number(k)] = a[k];
      }
    }
  }
};

// ------------------------------------------------- what the NTTs transform

// Polynomials of `limbs` limbs, limb i being modulo prime i.
struct TransformLimbs {
  Tables t;
  const u64* in;  // [polynomial][in_stride][N]
  u64* out;       // [polynomial][limbs][N]
  u32 limbs, in_stride;

  CKKS_HD u32 prime(u32 array) const { return array % limbs; }
  CKKS_HD u64 load(u32 array, u32 j) const {
    return in[t.offset(array / limbs * in_stride + array % limbs) + j];
  }
  CKKS_HD u64* scratch(u32 array) const { return out + t.offset(array); }
  CKKS_HD void store(u32 array, u32 j, u64 value) const { scratch(array)[j] = value; }
};

// Reads a residue modulo p as an integer of smallest magnitude, and gives it
// modulo q. See convert_centered() in poly.hpp.
CKKS_HD inline u64 centered(u64 x, const Modulus& p, const Modulus& q) {
  const u64 half = p.value() / 2;
  return q.sub(q.reduce(p.add(x, half)), q.reduce(half));
}

// The digits of polynomials, as in ckks::decompose(). Digit j is limb j, so
// modulo q_j it is known already. The arrays are the digits modulo the others.
struct SpreadDigits {
  Tables t;
  const u64* coefficients;  // [polynomial][limbs][N], not in NTT form
  u64* digits;              // [polynomial][digit][limbs + 1][N]
  u32 limbs;

  CKKS_HD u32 digit(u32 array) const { return array / limbs % limbs; }
  CKKS_HD u32 limb(u32 array) const {
    const u32 i = array % limbs;
    return i < digit(array) ? i : i + 1;
  }
  CKKS_HD u32 prime(u32 array) const { return t.prime_of(limb(array), limbs); }
  CKKS_HD u64 load(u32 array, u32 j) const {
    return centered(coefficients[t.offset(array / limbs) + j], t.q[digit(array)],
                    t.q[prime(array)]);
  }
  CKKS_HD u64* scratch(u32 array) const {
    return digits + t.offset(array / limbs * (limbs + 1) + limb(array));
  }
  CKKS_HD void store(u32 array, u32 j, u64 value) const { scratch(array)[j] = value; }
};

// The two NTTs that divide a value by one of its primes and round, as in
// divide_by_prime() in poly.cpp. There are `parts` values with limbs + 1 limbs,
// the last one being modulo the prime to divide by, number `dropped`.
//
// The value comes from source(part, limb, position), called once per residue.
// The result goes to sink(part, limb, position, residue).
template <class Source>
struct LastLimb {
  Tables t;
  Source source;
  u64* out;  // [part][N]
  u32 limbs, dropped;

  CKKS_HD u32 prime(u32) const { return dropped; }
  CKKS_HD u64 load(u32 array, u32 j) const { return source(array, limbs, j); }
  CKKS_HD u64* scratch(u32 array) const { return out + t.offset(array); }
  CKKS_HD void store(u32 array, u32 j, u64 value) const { scratch(array)[j] = value; }
};
template <class Source, class Sink>
struct SubtractAndDivide {
  Tables t;
  Source source;
  Sink sink;
  const u64* last;  // [part][N], from LastLimb
  u64* work;        // [part][limbs][N]
  u32 limbs, dropped;

  CKKS_HD u32 prime(u32 array) const { return array % limbs; }
  CKKS_HD u64 load(u32 array, u32 j) const {
    return centered(last[t.offset(array / limbs) + j], t.q[dropped], t.q[array % limbs]);
  }
  CKKS_HD u64* scratch(u32 array) const { return work + t.offset(array); }
  CKKS_HD void store(u32 array, u32 j, u64 remainder) const {
    const u32 part = array / limbs, limb = array % limbs;
    const Modulus& q = t.q[limb];
    const u64 difference = q.sub(source(part, limb, j), remainder);
    sink(part, limb, j, t.inv_q[dropped * t.primes + limb].mul(difference, q.value()));
  }
};

// ------------------------------------------------------ sources and sinks

// Several ciphertexts of the same size, the first one being stored apart.
struct Ciphertexts {
  const u64 *first, *others;
  std::size_t size;  // in residues

  CKKS_HD const u64* operator[](u32 k) const { return k == 0 ? first : others + (k - 1) * size; }
};

// The sum of ciphertexts.
struct Sum {
  Tables t;
  Ciphertexts terms;  // each [part][limbs][N]
  u32 count, limbs;

  CKKS_HD u64 operator()(u32 part, u32 limb, u32 j) const {
    const std::size_t index = t.offset(part * limbs + limb) + j;
    u64 sum = terms[0][index];
    for (u32 k = 1; k < count; ++k) sum = t.q[limb].add(sum, terms[k][index]);
    return sum;
  }
};

// The heart of key switching: the sum over j of digit_j * key_j. Parts 2k and
// 2k + 1 use the two halves of key number k. Polynomial k is found at k times
// the strides, which are 0 to apply all the keys to the same polynomial.
struct DigitsTimesKey {
  Tables t;
  const u64* c;       // [polynomial][c_stride][N]
  const u64* digits;  // [polynomial][digit_stride][N], from SpreadDigits
  u32 limbs, c_stride, digit_stride;
  const u64* keys[kMaxBatch];  // each [half][digit][prime][N]

  CKKS_HD u64 operator()(u32 part, u32 limb, u32 position) const {
    const u32 k = part / 2, half = part % 2, prime = t.prime_of(limb, limbs);
    const u64* own = c + t.offset(std::size_t{k} * c_stride + limb);
    const u64* spread = digits + t.offset(std::size_t{k} * digit_stride + limb);
    const u64* key = keys[k] + t.offset(half * t.special() * t.primes + prime);
    SumOfProducts sum;
    for (u32 j = 0; j < limbs; ++j) {
      const u64 digit = j == limb ? own[position] : spread[t.offset(j * (limbs + 1)) + position];
      sum.add(digit, key[t.offset(j * t.primes) + position], t.q[prime]);
    }
    return sum.value(t.q[prime]);
  }
};

struct WriteLimbs {
  Tables t;
  u64* out;  // [part][limbs][N]
  u32 limbs;

  CKKS_HD void operator()(u32 part, u32 limb, u32 j, u64 value) const {
    out[t.offset(part * limbs + limb) + j] = value;
  }
};

// The end of a rotation. Adds the part of the ciphertext that needed no key
// switching, applies X -> X^g, and adds another ciphertext.
struct FinishRotation {
  Tables t;
  u64* out;          // [ciphertext][2][limbs][N]
  const u64* c0;     // [ciphertext][c_stride][N], or null
  const u64* other;  // [ciphertext][2][limbs][N], or null
  u32 limbs, c_stride;
  u32 inverse_g[kMaxBatch];  // 1/g modulo 2N, for each ciphertext

  CKKS_HD void operator()(u32 part, u32 limb, u32 j, u64 value) const {
    const Modulus& q = t.q[limb];
    const u32 k = part / 2;
    if (c0 != nullptr && part % 2 == 0)
      value = q.add(value, c0[t.offset(std::size_t{k} * c_stride + limb) + j]);
    // automorphism() in poly.cpp tells where each output comes from. Here we
    // need where each input goes, hence the inverse of g.
    const u32 exponent = (inverse_g[k] * (2 * reverse_bits(j, t.log_n) + 1)) & (2 * t.n() - 1);
    const std::size_t to = t.offset(part * limbs + limb) + reverse_bits(exponent / 2, t.log_n);
    out[to] = other != nullptr ? q.add(value, other[to]) : value;
  }
};

// ------------------------------------- kernels with one residue per thread

// a += b, for the first limbs of two polynomials.
struct AddInto {
  Tables t;
  u64* a;
  const u64* b;

  CKKS_HD void operator()(u32 item) const { a[item] = t.q[item >> t.log_n].add(a[item], b[item]); }
};

// The product of (a, b) with itself, in three parts: a^2, 2ab, b^2.
struct Square {
  Tables t;
  const u64* in;  // [2][limbs][N]
  u64* out;       // [3][limbs][N]
  u32 limbs;

  CKKS_HD void operator()(u32 item) const {
    const Modulus& q = t.q[item >> t.log_n];
    const std::size_t part = t.offset(limbs);
    const u64 a = in[item], b = in[part + item];
    const u64 ab = q.mul(a, b);
    out[item] = q.mul(a, a);
    out[part + item] = q.add(ab, ab);
    out[2 * part + item] = q.mul(b, b);
  }
};

// The plaintext half of the matrix product: for each giant step g, the sum over
// b of rotated_b * diagonal_(g*baby_steps + b).
//
// Reading memory is what limits this kernel. So a thread computes several sums
// that share their inputs: both parts, for a few giant steps.
struct DiagonalSums {
  static constexpr u32 kGiants = 4;
  Tables t;
  Ciphertexts rotated;   // one per baby step, each [2][limbs][N]
  const u64* diagonals;  // [giant step * baby_steps + baby step][limbs][N]
  u64* out;              // [giant step][2][limbs][N]
  u32 limbs, baby_steps, giant_steps;

  std::size_t arrays() const { return (giant_steps + kGiants - 1) / kGiants * limbs; }

  CKKS_HD void operator()(u32 item) const {
    const u32 array = item >> t.log_n, j = item & (t.n() - 1);
    const u32 limb = array % limbs, first = array / limbs * kGiants;
    const u32 count = giant_steps - first < kGiants ? giant_steps - first : kGiants;
    const Modulus& q = t.q[limb];
    SumOfProducts sums[kGiants][2];
    for (u32 b = 0; b < baby_steps; ++b) {
      const u64* x = rotated[b] + t.offset(limb) + j;
      const u64 x0 = x[0], x1 = x[t.offset(limbs)];
      for (u32 g = 0; g < count; ++g) {
        const u64 d = diagonals[t.offset(((first + g) * baby_steps + b) * limbs + limb) + j];
        sums[g][0].add(x0, d, q);
        sums[g][1].add(x1, d, q);
      }
    }
    for (u32 g = 0; g < count; ++g)
      for (u32 part = 0; part < 2; ++part)
        out[t.offset(((first + g) * 2 + part) * limbs + limb) + j] = sums[g][part].value(q);
  }
};

}  // namespace ckks::gpu
