#!/bin/sh
# Builds OpenFHE 1.6.1 and FIDESlib 2.2.0 from source, for the benchmarks.
# Needs an NVIDIA GPU with CUDA 12 or 13. Takes about 30 minutes on Colab.
#
# Usage: sh install_libraries.sh <folder for the sources and the builds>
set -eu
mkdir -p "$1"
cd "$1"
prefix="$PWD/install"
jobs=$(nproc)

[ -d fideslib ] || git clone -q --depth 1 --branch v2.2.0 \
  https://github.com/CAPS-UMU/FIDESlib.git fideslib
[ -d openfhe ] || git clone -q --depth 1 --branch v1.6.1 --recurse-submodules \
  --shallow-submodules https://github.com/openfheorg/openfhe-development.git openfhe

# FIDESlib reads OpenFHE's internal data, so it needs a patched OpenFHE. The
# "minimal" patch makes members accessible and leaves OpenFHE's arithmetic as it
# is, so the same build serves to benchmark OpenFHE itself.
# These are the steps of FIDESlib's deps/build.sh, without OpenFHE's own tests.
if [ ! -f patched ]; then
  git -C openfhe apply "$PWD/fideslib/deps/fideslib-1.6.1-compile-minimal.patch"
  touch patched
fi
cmake -S openfhe -B openfhe/build -DCMAKE_BUILD_TYPE=Release -DBUILD_STATIC=ON \
  -DBUILD_UNITTESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF \
  -DCMAKE_INSTALL_PREFIX="$prefix"
cmake --build openfhe/build -j "$jobs"
cmake --install openfhe/build > /dev/null

cmake -S fideslib -B fideslib/build -DCMAKE_BUILD_TYPE=Release -DFIDESLIB_ARCH=auto \
  -DFIDESLIB_COMPILE_TESTS=OFF -DFIDESLIB_COMPILE_BENCHMARKS=OFF \
  -DOPENFHE_INSTALL_PREFIX="$prefix" -DFIDESLIB_INSTALL_PREFIX="$prefix"
cmake --build fideslib/build -j "$jobs"
cmake --install fideslib/build > /dev/null
echo "installed in $prefix"
