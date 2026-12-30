# mini-ckks

A from-scratch implementation of the CKKS homomorphic encryption scheme in C++20,
written to learn how it works. It classifies encrypted MNIST digits on the CPU, or on an
NVIDIA GPU with CUDA.

**This is a learning project. Do not protect real data with it:** it has not been
reviewed, is not constant-time and does not erase keys from memory.

## Build and test

Everything runs in a container with g++, CMake and OpenFHE. In PowerShell, from this folder:

```powershell
docker build -t mini-ckks-dev .
```

```powershell
docker run --rm -v "${PWD}:/src" mini-ckks-dev sh /src/run_tests.sh
```

## Encrypted MNIST

A client encrypts handwritten digits, and a server classifies them without being able to see
them. This needs a second image with PyTorch and NumPy:

```powershell
docker build -t mini-ckks-train training
```

```powershell
docker run --rm -v "${PWD}:/src" mini-ckks-train sh /src/run_mnist.sh 100 4
```

The numbers are how many test images to use and how many threads the server gets, or `gpu` in
place of the threads. The script
downloads MNIST if needed, trains the network if `models/mnist.txt` is missing, runs both
programs and compares their answers with the same network evaluated by NumPy in plaintext.

| | |
|---|---|
| Network | 784 -> 64 -> x^2 -> 10 |
| Accuracy in plaintext, all 10,000 test images | 97.91% |
| Accuracy encrypted, first 300 test images | 98.33%, same as in plaintext |
| Same prediction encrypted and in plaintext | 300 of 300 |
| Largest difference between scores | 6.6e-6, for scores up to 99 |
| Sent once by the client | 105 MB of evaluation keys |
| Sent per image / returned per image | 1 MB / 0.26 MB |

The programs in `apps/` only exchange files in a shared folder:

| | Client | Server |
|---|---|---|
| Has | the images, the secret key | the weights |
| Sees of the other side | the ten scores, the layer sizes | encrypted images, evaluation keys |

`run_mnist.sh` runs the server as a user who cannot open the client's folder. The server treats
its inputs as hostile: files that are damaged, of the wrong kind or out of range are skipped.

What this does not protect against:

- The server could return a wrong answer. Nothing proves that it ran the right network.
- The scores tell the client something about the weights, more so over many queries.
- If the client shows its decrypted scores to the server, it leaks information about its secret
  key (Li-Micciancio, 2021). It should share at most the predicted digit.

## On a GPU

[`gpu_colab.ipynb`](https://colab.research.google.com/github/jobboard048/mini-ckks/blob/main/gpu_colab.ipynb)
builds the CUDA version on Google Colab, runs all the tests, measures the times below and
classifies 300 encrypted images. To do it on your own machine with an NVIDIA GPU
(CMake 3.24 or later is needed; only CUDA 13.0 has been tested):

```sh
cmake -S . -B build -DCKKS_CUDA=ON && cmake --build build -j && ctest --test-dir build
```

On a Tesla T4, the network takes 3.1 ms per image, transfers included. One thread of the same
machine's 2.0 GHz Intel Xeon takes 349 ms, 113 times longer. The server answers 300 encrypted images
in 1.3 s, reading and writing files included, and all 300 predictions are the same as in plaintext.
The CPU code is not vectorized, so this ratio says more about this project than about GPUs and
CPUs in general.

How the port works:

- **The results are identical to the CPU version, bit for bit.** Both share the same modular
  arithmetic and the same butterflies, in `modarith.hpp` and `ntt.hpp`.
- **The NTT takes two passes over the data instead of 14.** Each block of 64 threads copies 512
  values that only interact with each other into its fast shared memory, and does 5 or 9 stages
  there. Each thread takes 8 values at a time into registers, so threads only wait for each other
  every 3 stages. The comment on `NttPass` in `kernels.hpp` explains the indexing.
- **The work around an NTT is done inside it**, when it reads its input and writes its output:
  splitting into digits, multiplying by the keys, dividing by a prime, permuting. A rotation is 8
  kernels, all of them NTTs.
- **Rotations are done together** when possible: up to 8 by each kernel. The first layer takes 54
  kernels.
- **Sums of products are reduced once at the end**, since 15 products fit in 128 bits.
- **Keys and weights stay in GPU memory.** Per image, only 1 MB goes in and 0.26 MB comes out.

The first version of the port had one kernel for each of these steps: 16 for a rotation, 267 for
the first layer. `bench_profile`, built with `-DCKKS_PROFILE=ON`, showed that NTTs took more than
half of the time, and that copies and conversions between primes took another 15%. On the same T4:

| | First version | Now | Speedup |
|---|---:|---:|---:|
| Rotation | 0.238 ms | 0.164 ms | 1.5 |
| 7 rotations of one ciphertext | 1.01 ms | 0.519 ms | 1.9 |
| Linear layer 784 -> 64 | 3.98 ms | 2.25 ms | 1.8 |
| Activation x^2 | 0.301 ms | 0.223 ms | 1.3 |
| Linear layer 64 -> 10 | 0.853 ms | 0.508 ms | 1.7 |
| Whole network | 5.04 ms | 2.92 ms | 1.7 |

Without CUDA, the same kernels run on the CPU, one thread after the other in a scrambled order.
This is slower than the normal CPU version, but it tests them on a machine without a GPU.

## Compared with OpenFHE and FIDESlib

[OpenFHE](https://github.com/openfheorg/openfhe-development) 1.6.1 is a widely used CPU library.
[FIDESlib](https://github.com/CAPS-UMU/FIDESlib) 2.2.0 is its GPU counterpart for CKKS. All three
split the matrix products into the same baby steps and giant steps, and run on the same machine:
Colab with a Tesla T4, and one thread of its 2.0 GHz Xeon.

With the parameters that the MNIST network needs, N = 2^14 and 4 primes, and the same keys
everywhere (one digit per prime, one special prime):

| | OpenFHE, CPU | mini-ckks, CPU | FIDESlib, T4 | mini-ckks, T4 |
|---|---:|---:|---:|---:|
| Rotation | 14.6 ms | 17.3 ms | 0.289 ms | 0.165 ms |
| 7 rotations of one ciphertext | 59.2 ms | 75.6 ms | 1.05 ms | 0.520 ms |
| Activation x^2 | 17.4 ms | 20.5 ms | 0.371 ms | 0.223 ms |
| Linear layer 784 -> 64 | 256 ms | 297 ms | 4.60 ms | 2.24 ms |
| Linear layer 64 -> 10 | 43.2 ms | 50.7 ms | 1.32 ms | 0.503 ms |
| Whole network | 316 ms | 367 ms | 6.33 ms | 2.92 ms |
| Whole network, best number of digits | 272 ms | 367 ms | 5.73 ms | 2.92 ms |

With larger parameters, N = 2^15 and 12 primes, on the T4:

| | FIDESlib, 3 digits | mini-ckks, 12 digits |
|---|---:|---:|
| Rotation | 1.19 ms | 1.88 ms |
| 7 rotations of one ciphertext | 4.46 ms | 6.76 ms |
| Activation x^2 | 1.53 ms | 2.18 ms |
| Linear layer 784 -> 64 | 21.2 ms | 28.1 ms |
| Linear layer 64 -> 10 | 8.97 ms | 9.49 ms |
| Whole network | 32.0 ms | 40.5 ms |

What to make of it:

- **On the CPU, OpenFHE is faster.** mini-ckks takes 16% longer with the same keys.
- **On the GPU, mini-ckks is about twice as fast as FIDESlib on this small problem.** It is the
  problem that mini-ckks was tuned for.
- **FIDESlib is faster with larger parameters.** It can put several primes in one digit, so key
  switching needs fewer NTTs. mini-ckks cannot.
- Both libraries do far more than this project, bootstrapping to begin with.

How it was measured:

- Each time is the median of three rounds, and each round is the median of 5 to 500 runs after a
  warm-up. GPU times include waiting for the result, but no transfers.
- Every program decrypts the output of the network and checks it.
- For FIDESlib's layers and network, the tables show its own matrix product function. It was faster
  than the same steps written with its basic operations.
- "Best number of digits" is the fastest of 1, 2 and 4 digits: 1 for both libraries. For OpenFHE,
  1 and 2 digits were measured in a separate session.
- The libraries were compiled with their default options, so OpenFHE does not use AVX-512.
- Colab's machines are shared. Between two sessions, GPU times changed by up to 8% in the first
  table and 20% in the second.

To reproduce this, run
[`benchmarks_colab.ipynb`](https://colab.research.google.com/github/jobboard048/mini-ckks/blob/main/benchmarks_colab.ipynb).

## Code, from the bottom up

| File | Contents |
|---|---|
| `modarith` | Barrett and Shoup modular multiplication, NTT-friendly primes |
| `ntt` | Negacyclic number theoretic transform with lazy reduction |
| `context` | Parameters, precomputed tables, 128-bit security check |
| `poly` | RNS polynomials, and division by the last prime (the core of rescaling) |
| `encoder` | Complex vectors to and from integer polynomials |
| `sampling` | ChaCha20 generator; ternary, error and uniform distributions |
| `scheme` | Keys, encryption, addition, multiplication, rescaling |
| `keyswitch` | Key switching, relinearization, slot rotation, conjugation |
| `operators` | Matrix-vector product, bias, polynomial activation |
| `serialize` | Files for keys and ciphertexts, checked when loaded |
| `gpu` | The server's operations on a GPU. In `src/gpu/`: `kernels.hpp` has what each thread computes, `engine.cu` the order of the kernels, `backend.hpp` memory and launches |

`examples/demo.cpp` is the shortest complete use of the library. `examples/network.cpp` runs
a 784 -> 64 -> x^2 -> 10 neural network with random weights on an encrypted vector. `bench/` has
the benchmarks.

## Default parameters

N = 2^14 (8192 slots), primes of 60 + 3 x 40 bits, scale 2^40. That allows three
multiplications in a row. Key switching adds a special prime P of 61 bits, for a total of
log2(QP) = 241, against a limit of 438 for 128-bit security.

## Key switching

This is hybrid key switching with one prime per digit: a ciphertext part is split into its
residues modulo each prime, every digit is multiplied by its own key, and the sum is divided
by P, which also divides the noise. The comment at the top of `keyswitch.hpp` explains why.

Digits are read as centered integers, in [-q/2, q/2]. With digits in [0, q) the average q/2
does not cancel out and piles up in the slots whose root of unity is closest to 1: slot 0 was
measured to be up to 280 times noisier than the median slot.

A rotation key covers one step count and takes about 5 MB with the default parameters.

## Matrix-vector product

The weights are plaintext and the vector is encrypted. A 64 x 784 matrix is padded to
64 x 1024 and read along its 64 diagonals, so that each one multiplies a rotation of the
vector slot by slot. The comment on `MatrixPlan` in `operators.hpp` has the formulas. Three
ideas make it affordable:

- **Baby-step giant-step** groups the diagonals 8 by 8. With the 4 rotations that add up the
  blocks of columns, the product takes 18 rotations instead of 67.
- **Hoisting** splits the vector into digits once for all baby steps.
- **Weights are scaled by the prime that rescaling removes**, so the scale of the vector is
  exactly the same after the layer.

A layer uses one level, and so does the x^2 activation: the network above uses all three.

Times on one thread of an Intel i5-8350U, from `examples/network.cpp` running alone.
`run_tests.sh` also runs it, but next to another build, so the times it shows are higher.

| Step | Time |
|---|---|
| Linear layer 784 -> 64 | 399 ms |
| Activation x^2 | 19 ms |
| Linear layer 64 -> 10 | 66 ms |
| 7 rotations, separate / hoisted | 160 / 117 ms |

## How it is tested

- Each layer is compared with an independent definition: schoolbook polynomial products,
  direct evaluation of the encoding, the RFC 8439 vector for ChaCha20.
- Measured encryption and key switching noise are compared with their theoretical size, in
  both directions.
- All tests also run with the address and undefined behaviour sanitizers.
- `tools/openfhe_check.py` exchanges keys and ciphertexts with OpenFHE. Each library decrypts
  the other's ciphertexts and uses the other's relinearization key. Given the same inputs,
  multiply + rescale, relinearize and rotate must produce identical residues.
- Hoisted rotations must equal separate ones bit for bit. Matrix products of 15 shapes and
  the whole network are compared with plaintext results, on every slot.
- Every GPU operation must give the same residues as the CPU version: 8 NTT sizes, every level,
  8 matrix shapes. This passed on a Tesla T4, several times in a row to look for races.
- Loading is tested on files that are cut short, have flipped bits, or are forged with a
  correct checksum.

## Known limits

- There is no bootstrapping: three multiplications in a row is the limit.
- The CPU version is single-threaded, with no vectorization or performance work. The server only
  uses several threads to process several images.
- The GPU version handles one image at a time. It covers what the server needs: key generation,
  encryption and general polynomial activations stay on the CPU.
- Key switching always uses one digit per prime. Its cost grows with the square of the number of
  primes, so it gets slow for deep circuits.

## Milestones

1. **CKKS on CPU (done)**
2. **Key switching: relinearization and slot rotations (done)**
3. **Homomorphic operators: matrix-vector product, polynomial activation (done)**
4. **Encrypted MNIST pipeline with separate client and server (done)**
5. **CUDA port (done)**
6. **Benchmarks against OpenFHE and FIDESlib (done)**
