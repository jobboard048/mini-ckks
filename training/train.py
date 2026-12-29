"""Trains the 784 -> 64 -> x^2 -> 10 network and exports it for the server.

Usage: python train.py <MNIST folder> <output model file>
"""
import sys

import numpy as np
import torch
from torch import nn

import mnist

EPOCHS, BATCH, PEAK_RATE, WEIGHT_DECAY = 20, 128, 4e-3, 1e-4
VALIDATION = 5000  # training images set aside to watch progress


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.first, self.second = nn.Linear(784, 64), nn.Linear(64, 10)

    def forward(self, x):
        # x^2 is the only activation here because it is one encrypted product.
        return self.second(self.first(x) ** 2)


def main(folder, output):
    torch.manual_seed(1)
    images, labels = mnist.load(folder, "train")
    x, y = torch.tensor(images, dtype=torch.float32), torch.tensor(labels)
    x_val, y_val, x, y = x[-VALIDATION:], y[-VALIDATION:], x[:-VALIDATION], y[:-VALIDATION]

    model = Network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_RATE, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, PEAK_RATE, epochs=EPOCHS, steps_per_epoch=-(-len(x) // BATCH))
    for epoch in range(EPOCHS):
        for batch in torch.randperm(len(x)).split(BATCH):
            loss = nn.functional.cross_entropy(model(x[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        with torch.no_grad():
            accuracy = (model(x_val).argmax(1) == y_val).double().mean().item()
        print(f"epoch {epoch + 1:2}: loss {loss.item():.4f}, validation accuracy {accuracy:.2%}")

    mnist.save_model(output, [(layer.weight.detach().numpy(), layer.bias.detach().numpy())
                              for layer in (model.first, model.second)])

    # From here on, only the exported file counts.
    layers = mnist.load_model(output)
    test_images, test_labels = mnist.load(folder, "t10k")
    hidden, scores = mnist.evaluate(layers, np.concatenate([images, test_images]))
    print(f"test accuracy {np.mean(scores[len(images):].argmax(1) == test_labels):.2%} on "
          f"{len(test_labels)} images")
    # After the last layer the modulus is 2^60 and the scale 2^40, so a score
    # must stay below 2^19 in absolute value or decryption returns garbage.
    print(f"largest values: {abs(hidden).max():.1f} before x^2, {(hidden**2).max():.1f} after, "
          f"{abs(scores).max():.1f} in the scores (limit {2**19})")
    if abs(scores).max() * 100 > 2**19:
        sys.exit("the scores are too large to be computed safely under encryption")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
