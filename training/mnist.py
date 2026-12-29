"""Reads the MNIST files and evaluates exported models, with NumPy only."""
import pathlib

import numpy as np


def load(folder, split):
    """Returns (images, labels): pixels in [0, 1], one image per row."""
    folder = pathlib.Path(folder)
    images = np.fromfile(folder / f"{split}-images-idx3-ubyte", np.uint8)
    labels = np.fromfile(folder / f"{split}-labels-idx1-ubyte", np.uint8)
    return images[16:].reshape(-1, 784) / 255.0, labels[8:].astype(np.int64)


def save_model(path, layers):
    """Writes [(weights, bias), (weights, bias)] in the format the server reads."""
    text = ["mini-ckks-model 1"]
    for i, (weights, bias) in enumerate(layers):
        if i > 0:
            text.append("square")
        text.append(f"linear {weights.shape[0]} {weights.shape[1]}")
        text += [" ".join(f"{v:.9g}" for v in row) for row in weights]
        text.append(" ".join(f"{v:.9g}" for v in bias))
    pathlib.Path(path).write_text("\n".join(text) + "\n")


def load_model(path):
    words = iter(pathlib.Path(path).read_text().split())
    assert [next(words), next(words)] == ["mini-ckks-model", "1"]
    layers = []
    for word in words:
        if word == "square":
            continue
        assert word == "linear"
        rows, cols = int(next(words)), int(next(words))
        values = np.array([float(next(words)) for _ in range(rows * cols + rows)])
        layers.append((values[: rows * cols].reshape(rows, cols), values[rows * cols :]))
    return layers


def evaluate(layers, x):
    """Returns (hidden values before the activation, scores), in float64."""
    (w1, b1), (w2, b2) = layers
    hidden = x @ w1.T + b1
    return hidden, hidden**2 @ w2.T + b2
