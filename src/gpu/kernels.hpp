// What each GPU thread does. Except for the NTT, a kernel computes one residue
// per thread, so its body is the formula for that residue.
//
// Kernels work on batches of arrays of N residues, stored one after the other.
// The index of a thread ("item") gives an array number in its high bits and a
// position in that array in its low bits.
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
  CKKS_HD u32 array_of(u32 item) const { return item >> log_n; }
  CKKS_HD u32 position_of(u32 item) const { return item & (n() - 1); }
  CKKS_HD std::size_t offset(std::size_t array) const { return array << log_n; }
};

// Bounds the size of the tables below: key switching handles digits * digits
// arrays at once.
inline constexpr u32 kMaxDigits = 15;
inline constexpr u32 kMaxPattern = kMaxDigits * (kMaxDigits + 1);

// Which arrays a kernel works on, and the prime of each. It is a pattern of
// `period` arrays that is repeated every `stride` arrays, once per ciphertext
// part for example.
struct Batch {
  u64* data = nullptr;
  u32 repeats = 1, stride = 0, period = 0;
  std::uint8_t slot[kMaxPattern] = {}, prime[kMaxPattern] = {};

  void add(std::size_t array_slot, std::size_t prime_index) {
    if (period == kMaxPattern) throw std::logic_error("Batch: too many arrays");
    slot[period] = static_cast<std::uint8_t>(array_slot);
    prime[period] = static_cast<std::uint8_t>(prime_index);
    ++period;
  }
  u32 count() const { return repeats * period; }

  CKKS_HD u64* array(u32 k, const Tables& t) const {
    return data + t.offset(std::size_t{k / period} * stride + slot[k % period]);
  }
  CKKS_HD u32 prime_of(u32 k) const { return prime[k % period]; }
};

CKKS_HD inline u32 reverse_bits(u32 x, int bits) {
#ifdef __CUDA_ARCH__
  return __brev(x) >> (32 - bits);  // a single instruction
#else
  return static_cast<u32>(bit_reverse(x, bits));
#endif
}

// Several consecutive stages of an NTT.
//
// Doing one stage per kernel would read and write all the data in slow memory
// log2(N) times. Instead, a block of threads copies 2^block_log values that only
// interact with each other into its fast shared memory, does `stages` stages
// there, and writes them back. With 512 values per block, two such passes are
// enough: 5 + 9 stages for N = 2^14.
//
// Bits of a position in the polynomial, from high to low:
//
//   group  - `first` bits, consumed by the earlier stages
//   row    - `stages` bits, the ones this pass works on
//   column - the rest. A block takes several adjacent columns, since the GPU
//            reads memory in runs of adjacent words.
//
// In shared memory, value v has its row in the high bits and its column in the
// low bits. This makes a block look like a small NTT of its own.
template <bool kForward>
struct NttPass {
  Tables t;
  Batch batch;
  int first = 0, stages = 0, block_log = 0;
  bool last = false;  // whether to finish: reduce to [0, q), and divide by N if inverse

  CKKS_HD int phases() const { return stages + 2; }

  CKKS_HD void operator()(int phase, u32 block, u32 thread, u64* shared) const {
    const int blocks_log = t.log_n - block_log;  // blocks per array
    const u32 array = block >> blocks_log;
    const u32 block_in_array = block & ((u32{1} << blocks_log) - 1);
    const u32 prime = batch.prime_of(array);
    const u64 q = t.q[prime].value();

    const int column_bits = t.log_n - first - stages;
    const int block_column_bits = block_log - stages;
    const int block_group_shift = column_bits - block_column_bits;
    const u32 group = block_in_array >> block_group_shift;

    if (phase == 0 || phase == stages + 1) {
      const u32 first_column = (block_in_array & ((u32{1} << block_group_shift) - 1))
                               << block_column_bits;
      const u32 half = u32{1} << (block_log - 1);
      u64* data = batch.array(array, t);
      for (u32 v = thread; v < 2 * half; v += half) {  // two values per thread
        const u32 row = v >> block_column_bits;
        const u32 column = first_column | (v & ((u32{1} << block_column_bits) - 1));
        u64& value = data[(((group << stages) | row) << column_bits) | column];
        if (phase == 0) shared[v] = value;
        else if (!last) value = shared[v];
        else value = kForward ? reduce_4q(shared[v], q) : t.inv_n[prime].mul(shared[v], q);
      }
      return;
    }

    // One butterfly per thread. In the notation of ntt.cpp, this is stage
    // m = 2^(first + stage).
    const int stage = kForward ? phase - 1 : stages - phase;
    const int distance_log = block_log - stage - 1;
    const u32 i = thread >> distance_log;
    const u32 j = thread & ((u32{1} << distance_log) - 1);
    const u32 x = (i << (distance_log + 1)) | j;
    const u32 y = x + (u32{1} << distance_log);
    const u32 root = (((u32{1} << first) + group) << stage) + i;
    if constexpr (kForward)
      forward_butterfly(shared[x], shared[y], t.roots[t.offset(prime) + root], q);
    else
      inverse_butterfly(shared[x], shared[y], t.inv_roots[t.offset(prime) + root], q);
  }
};

struct CopyArrays {
  Tables t;
  Batch in, out;

  CKKS_HD void operator()(u32 item) const {
    const u32 k = t.array_of(item), j = t.position_of(item);
    out.array(k, t)[j] = in.array(k, t)[j];
  }
};

// Reads residues modulo one prime as integers of smallest magnitude, and writes
// them modulo another prime. See convert_centered() in poly.hpp.
struct ConvertCentered {
  Tables t;
  Batch in, out;

  CKKS_HD void operator()(u32 item) const {
    const u32 k = t.array_of(item), j = t.position_of(item);
    const Modulus& p = t.q[in.prime_of(k)];
    const Modulus& q = t.q[out.prime_of(k)];
    const u64 half = p.value() / 2;
    out.array(k, t)[j] = q.sub(q.reduce(p.add(in.array(k, t)[j], half)), q.reduce(half));
  }
};

// The end of divide_by_prime(): (x - r) / q_dropped, for a remainder r.
struct SubtractAndDivide {
  Tables t;
  const u64* x;  // [part][limbs + 1][N], the last limb being the dropped one
  const u64* r;  // [part][limbs][N]
  u64* out;      // [part][limbs][N]
  u32 limbs, dropped;

  CKKS_HD void operator()(u32 item) const {
    const u32 k = t.array_of(item), j = t.position_of(item);
    const u32 part = k / limbs, i = k % limbs;
    const Modulus& q = t.q[i];
    const u64 difference = q.sub(x[t.offset(part * (limbs + 1) + i) + j], r[item]);
    out[item] = t.inv_q[dropped * t.primes + i].mul(difference, q.value());
  }
};

// The heart of key switching: sum over j of digit_j * key_j, for both halves of
// the key.
struct DigitsTimesKey {
  Tables t;
  const u64* digits;  // [digit][limbs + 1][N], the last limb being modulo the special prime
  const u64* key;     // [half][digit][prime][N]
  u64* out;           // [half][limbs + 1][N]
  u32 limbs;

  CKKS_HD void operator()(u32 item) const {
    const u32 k = t.array_of(item), position = t.position_of(item);
    const u32 half = k / (limbs + 1), i = k % (limbs + 1);
    const u32 special = t.primes - 1, prime = i < limbs ? i : special;
    const Modulus& q = t.q[prime];
    SumOfProducts sum;
    for (u32 j = 0; j < limbs; ++j)
      sum.add(digits[t.offset(j * (limbs + 1) + i) + position],
              key[t.offset((half * special + j) * t.primes + prime) + position], q);
    out[item] = sum.value(q);
  }
};

// The end of a rotation: adds the part that needed no key switching, then
// applies X -> X^g. See automorphism() in poly.cpp for the formula.
struct AddAndPermute {
  Tables t;
  const u64* switched;  // [2][limbs][N]
  const u64* c0;        // [limbs][N]
  u64* out;             // [2][limbs][N]
  u32 limbs, g;

  CKKS_HD void operator()(u32 item) const {
    const u32 k = t.array_of(item), j = t.position_of(item);
    const u32 exponent = (g * (2 * reverse_bits(j, t.log_n) + 1)) & (2 * t.n() - 1);
    const std::size_t source = t.offset(k) + reverse_bits(exponent / 2, t.log_n);
    const u64 value = switched[source];
    out[item] = k < limbs ? t.q[k].add(value, c0[source]) : value;
  }
};

// a += b, for arrays of `limbs` limbs.
struct AddInto {
  Tables t;
  u64* a;
  const u64* b;
  u32 limbs;

  CKKS_HD void operator()(u32 item) const {
    a[item] = t.q[t.array_of(item) % limbs].add(a[item], b[item]);
  }
};

// The product of (a, b) with itself, in three parts: a^2, 2ab, b^2.
struct Square {
  Tables t;
  const u64* in;  // [2][limbs][N]
  u64* out;       // [3][limbs][N]
  u32 limbs;

  CKKS_HD void operator()(u32 item) const {
    const Modulus& q = t.q[t.array_of(item)];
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
struct DiagonalSums {
  Tables t;
  const u64* rotated;    // [baby step][2][limbs][N]
  const u64* diagonals;  // [giant step * baby_steps + baby step][limbs][N]
  u64* out;              // [giant step][2][limbs][N]
  u32 limbs, baby_steps;

  CKKS_HD void operator()(u32 item) const {
    const u32 k = t.array_of(item), j = t.position_of(item);
    const u32 giant = k / (2 * limbs), part_and_limb = k % (2 * limbs);
    const u32 limb = part_and_limb % limbs;
    const Modulus& q = t.q[limb];
    SumOfProducts sum;
    for (u32 b = 0; b < baby_steps; ++b)
      sum.add(rotated[t.offset(b * 2 * limbs + part_and_limb) + j],
              diagonals[t.offset((giant * baby_steps + b) * limbs + limb) + j], q);
    out[item] = sum.value(q);
  }
};

}  // namespace ckks::gpu
