#!/bin/sh
# Run inside the mini-ckks-train container or on Google Colab: [images] [threads | gpu]
# Encrypts MNIST test images, classifies them without decrypting them, and
# compares the answers with the same network in plaintext. Trains the network
# first if there is no model yet.
set -eu
images=${1:-100}
threads=${2:-4}
root=$(cd "$(dirname "$0")" && pwd)
model=$root/models/mnist.txt
data=$root/data/mnist
python=/opt/train/bin/python
[ -x $python ] || python=python3
if [ "$threads" = gpu ] && command -v nvcc >/dev/null; then
  bin=/tmp/build/cuda; cuda=ON
else
  bin=/tmp/build/release; cuda=OFF
fi

if command -v ninja >/dev/null; then export CMAKE_GENERATOR=Ninja; fi
cmake -S "$root" -B $bin -DCKKS_CUDA=$cuda >/dev/null
cmake --build $bin --target client server -j 4 >$bin/build.log 2>&1 || { cat $bin/build.log; exit 1; }
$python "$root/training/download_mnist.py" "$data"
[ -f "$model" ] || $python "$root/training/train.py" "$data" "$model"

# The server runs as another user, who cannot open the client's folder.
work=$(mktemp -d)
mkdir "$work/private" "$work/shared"
chmod 711 "$work"
chmod 700 "$work/private"
chown nobody "$work/shared"
as_server() { setpriv --reuid=nobody --regid=nogroup --clear-groups "$@"; }

echo "--- client"
$bin/client keygen "$work/private" "$work/shared"
$bin/client encrypt "$work/private" "$work/shared" "$data/t10k-images-idx3-ubyte" 0 "$images"
if as_server cat "$work/private/secret_key.bin" >/dev/null 2>&1; then
  echo "the server can read the secret key"; exit 1
fi
echo "--- server"
as_server $bin/server "$model" "$work/shared" "$threads"
echo "--- client"
$bin/client decrypt "$work/private" "$work/shared"
echo "--- comparison with plaintext"
$python "$root/training/compare.py" "$model" "$data" "$work/private/scores.csv"
rm -r "$work"
