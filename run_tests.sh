#!/bin/sh
# Run inside the container. At the same time: builds and tests the optimized
# version then cross-checks it against OpenFHE, and builds and tests a version
# with the address and undefined behaviour sanitizers.
set -u
build=/tmp/build
run() {
  dir=$build/$1; shift
  cmake -G Ninja -S /src -B "$dir" "$@" >/dev/null &&
  ninja -C "$dir" -j 3 &&
  ctest --test-dir "$dir" -j 3 --output-on-failure
}
show() { # name, exit status: a summary on success, the whole log on failure
  echo "=== $1"
  if [ "$2" -eq 0 ]; then grep -E 'Test +#|tests passed|warning' $build/$1.log
  else cat $build/$1.log; fi
}
mkdir -p $build
run sanitize -DCKKS_SANITIZE=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo >$build/sanitize.log 2>&1 &
run release >$build/release.log 2>&1; release=$?
show release $release
openfhe=1
if [ $release -eq 0 ]; then
  echo "=== examples"
  $build/release/demo
  $build/release/network
  echo "=== OpenFHE cross-check"
  /opt/venv/bin/python /src/tools/openfhe_check.py $build/release/openfhe_interop; openfhe=$?
fi
wait $!; sanitize=$?
show sanitize $sanitize
[ $release -eq 0 ] && [ $openfhe -eq 0 ] && [ $sanitize -eq 0 ]
