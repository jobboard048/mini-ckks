#!/bin/sh
# Run inside the mini-ckks-train container: [images] [threads]
# Encrypts MNIST test images, classifies them without decrypting them, and
# compares the answers with the same network in plaintext. Trains the network
# first if there is no model yet.
set -eu
images=${1:-100}
threads=${2:-4}
model=/src/models/mnist.txt
data=/src/data/mnist
python=/opt/train/bin/python
bin=/tmp/build/release

cmake -G Ninja -S /src -B $bin >/dev/null
ninja -C $bin client server | tail -1
$python /src/training/download_mnist.py $data
[ -f $model ] || $python /src/training/train.py $data $model

# The server runs as another user, who cannot open the client's folder.
work=$(mktemp -d)
mkdir "$work/private" "$work/shared"
chmod 711 "$work"
chmod 700 "$work/private"
chown nobody "$work/shared"
as_server() { setpriv --reuid=nobody --regid=nogroup --clear-groups "$@"; }

echo "--- client"
$bin/client keygen "$work/private" "$work/shared"
$bin/client encrypt "$work/private" "$work/shared" $data/t10k-images-idx3-ubyte 0 "$images"
if as_server cat "$work/private/secret_key.bin" >/dev/null 2>&1; then
  echo "the server can read the secret key"; exit 1
fi
echo "--- server"
as_server $bin/server $model "$work/shared" "$threads"
echo "--- client"
$bin/client decrypt "$work/private" "$work/shared"
echo "--- comparison with plaintext"
$python /src/training/compare.py $model $data "$work/private/scores.csv"
rm -r "$work"
