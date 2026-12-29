// Memory and kernel launches. There are two versions of everything here: CUDA,
// and an emulation on the CPU that needs no GPU.
//
// The emulation exists to test kernels. It runs the threads of a block one after
// the other in a scrambled order, and fills new memory with garbage, so code
// that relies on thread order or on zeroed memory gives wrong results. It says
// nothing about speed, and cannot detect every mistake a real GPU would reveal.
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "ckks/modarith.hpp"

#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include <cstring>
#endif

namespace ckks::gpu {

using u32 = std::uint32_t;

// Threads per block, for kernels where threads do not cooperate.
inline constexpr u32 kThreads = 256;

#ifdef __CUDACC__

inline void check(cudaError_t status, const char* action) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("CUDA: ") + action + ": " + cudaGetErrorString(status));
}

inline std::string start_device() {
  int device = 0, has_pools = 0;
  check(cudaGetDevice(&device), "find a GPU");
  check(cudaDeviceGetAttribute(&has_pools, cudaDevAttrMemoryPoolsSupported, device),
        "query the GPU");
  if (!has_pools) throw std::runtime_error("CUDA: this GPU does not support memory pools");
  // Keep freed memory for the next allocation instead of returning it.
  cudaMemPool_t pool;
  check(cudaDeviceGetDefaultMemPool(&pool, device), "get the memory pool");
  std::uint64_t threshold = UINT64_MAX;
  check(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold),
        "configure the memory pool");
  cudaDeviceProp properties;
  check(cudaGetDeviceProperties(&properties, device), "query the GPU");
  return properties.name;
}

inline void wait_for_device() { check(cudaDeviceSynchronize(), "wait"); }

// Allocations, copies and kernels all go through the default stream, which runs
// them in order. Memory can therefore be freed while a kernel that uses it is
// still queued: it is only reused by later work.
template <class T>
std::shared_ptr<T[]> allocate(std::size_t count) {
  void* p = nullptr;
  check(cudaMallocAsync(&p, count * sizeof(T), 0), "allocate memory");
  return std::shared_ptr<T[]>(static_cast<T*>(p), [](T* q) { cudaFreeAsync(q, 0); });
}

template <class T>
void copy_to_device(T* to, const T* from, std::size_t count) {
  check(cudaMemcpy(to, from, count * sizeof(T), cudaMemcpyHostToDevice), "copy to the GPU");
}
template <class T>
void copy_from_device(T* to, const T* from, std::size_t count) {
  check(cudaMemcpy(to, from, count * sizeof(T), cudaMemcpyDeviceToHost), "copy from the GPU");
}

template <class Body>
__global__ void items_kernel(Body body, u32 count) {
  const u32 item = blockIdx.x * blockDim.x + threadIdx.x;
  if (item < count) body(item);
}

template <class Body>
__global__ void blocks_kernel(Body body, int phases) {
  extern __shared__ u64 shared[];
  for (int phase = 0; phase < phases; ++phase) {
    body(phase, blockIdx.x, threadIdx.x, shared);
    __syncthreads();
  }
}

// Calls body(item) for every item below count, each in its own thread.
template <class Body>
void run_items(std::size_t count, const Body& body) {
  if (count > UINT32_MAX - kThreads) throw std::invalid_argument("run_items: too many items");
  const u32 items = static_cast<u32>(count);
  items_kernel<Body><<<(items + kThreads - 1) / kThreads, kThreads>>>(body, items);
  check(cudaGetLastError(), "launch a kernel");
}

// Calls body(phase, block, thread, shared) for every thread of every block. The
// threads of a block share `shared_values` words of fast memory, and wait for
// each other between phases.
template <class Body>
void run_blocks(u32 blocks, u32 threads, std::size_t shared_values, const Body& body) {
  blocks_kernel<Body><<<blocks, threads, shared_values * sizeof(u64)>>>(body, body.phases());
  check(cudaGetLastError(), "launch a kernel");
}

#else

inline std::string start_device() { return "CPU emulation"; }
inline void wait_for_device() {}

template <class T>
std::shared_ptr<T[]> allocate(std::size_t count) {
  std::shared_ptr<T[]> p(new T[count]);
  std::memset(static_cast<void*>(p.get()), 0xDD, count * sizeof(T));
  return p;
}

template <class T>
void copy_to_device(T* to, const T* from, std::size_t count) {
  std::copy_n(from, count, to);
}
template <class T>
void copy_from_device(T* to, const T* from, std::size_t count) {
  std::copy_n(from, count, to);
}

// A permutation of [0, threads), for a power of two.
inline u32 scramble(u32 k, u32 threads) { return (k * 167 + 89) & (threads - 1); }

template <class Body>
void run_items(std::size_t count, const Body& body) {
  if (count > UINT32_MAX - kThreads) throw std::invalid_argument("run_items: too many items");
  const u32 items = static_cast<u32>(count);
  for (u32 block = (items + kThreads - 1) / kThreads; block-- > 0;)
    for (u32 k = 0; k < kThreads; ++k) {
      const u32 item = block * kThreads + scramble(k, kThreads);
      if (item < items) body(item);
    }
}

template <class Body>
void run_blocks(u32 blocks, u32 threads, std::size_t shared_values, const Body& body) {
  std::vector<u64> shared(shared_values);
  for (u32 block = blocks; block-- > 0;) {
    std::fill(shared.begin(), shared.end(), 0xDDDDDDDDDDDDDDDD);
    for (int phase = 0; phase < body.phases(); ++phase)
      for (u32 k = 0; k < threads; ++k) body(phase, block, scramble(k, threads), shared.data());
  }
}

#endif

}  // namespace ckks::gpu
