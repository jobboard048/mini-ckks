"""Downloads MNIST into a folder, checks it and unpacks it.

Usage: python download_mnist.py <folder>
"""
import gzip
import hashlib
import pathlib
import sys
import urllib.request

BASE = "https://ossci-datasets.s3.amazonaws.com/mnist/"  # the mirror torchvision uses
FILES = {
    "train-images-idx3-ubyte": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


def main(folder):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        target = folder / name
        if target.exists():
            continue
        with urllib.request.urlopen(BASE + name + ".gz", timeout=60) as response:
            packed = response.read()
        if hashlib.sha256(packed).hexdigest() != digest:
            sys.exit(f"{name}: unexpected content, SHA-256 {hashlib.sha256(packed).hexdigest()}")
        target.write_bytes(gzip.decompress(packed))
        print(f"{name}: {target.stat().st_size} bytes")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
