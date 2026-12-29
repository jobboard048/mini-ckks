"""Compares the scores decrypted by the client with the same network in NumPy.

Usage: python compare.py <model file> <MNIST folder> <scores.csv>
"""
import sys

import numpy as np

import mnist


def main(model, folder, scores_file):
    images, labels = mnist.load(folder, "t10k")
    rows = np.loadtxt(scores_file, delimiter=",", ndmin=2)
    index, encrypted = rows[:, 0].astype(int), rows[:, 1:]
    _, plain = mnist.evaluate(mnist.load_model(model), images)
    accuracy = lambda scores, which: np.mean(scores.argmax(1) == labels[which])
    everything = np.arange(len(labels))

    agree = int(np.sum(encrypted.argmax(1) == plain[index].argmax(1)))
    error = abs(encrypted - plain[index]).max()
    print(f"same prediction encrypted and in plaintext: {agree} of {len(index)}")
    print(f"accuracy on these images: {accuracy(encrypted, index):.2%} encrypted, "
          f"{accuracy(plain[index], index):.2%} in plaintext")
    print(f"accuracy on all {len(labels)} test images, in plaintext: {accuracy(plain, everything):.2%}")
    print(f"scores: largest error {error:.1e}, largest value {abs(plain[index]).max():.1f}")
    if agree != len(index) or error > 1e-2:
        sys.exit("encrypted and plaintext results DIFFER")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
