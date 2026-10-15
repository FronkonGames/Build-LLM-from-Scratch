"""Quest 2.3 Challenge Yourself.

Match our gradients with PyTorch, compare SGD and Adam, save the
model, and run one pass on the GPU when there is one.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from pytorch_bridge import ExcitementClassifier, Value


def train(model, features, targets, optimizer, steps=200):
    loss_fn = nn.MSELoss()
    history = []
    for _ in range(steps):
        loss = loss_fn(model(features), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(loss.item())
    return history


if __name__ == "__main__":
    a_ours, b_ours = Value(2.0), Value(3.0)
    ours = a_ours * b_ours + a_ours
    ours.backward()

    a_torch = torch.tensor(2.0, requires_grad=True)
    b_torch = torch.tensor(3.0, requires_grad=True)
    theirs = a_torch * b_torch + a_torch
    theirs.backward()

    print(f"{'param':<6} {'Value':>8} {'PyTorch':>8}")
    print(f"{'a':<6} {a_ours.grad:8.1f} {a_torch.grad.item():8.1f}")
    print(f"{'b':<6} {b_ours.grad:8.1f} {b_torch.grad.item():8.1f}")

    features = torch.tensor([
        [3.0, 3.0],
        [0.0, 3.0],
        [2.0, 2.0],
        [0.0, 2.0],
        [1.0, 4.0],
        [3.0, 1.0],
    ])
    targets = torch.tensor([[1.0], [0.0], [1.0], [0.0], [0.0], [1.0]])

    sgd_model = ExcitementClassifier()
    adam_model = ExcitementClassifier()
    sgd_loss = train(sgd_model, features, targets, torch.optim.SGD(sgd_model.parameters(), lr=0.05))
    adam_loss = train(adam_model, features, targets, torch.optim.Adam(adam_model.parameters(), lr=0.05))
    print(f"SGD final loss  {sgd_loss[-1]:.4f}")
    print(f"Adam final loss {adam_loss[-1]:.4f}")

    folder = Path(__file__).parent
    plt.figure(figsize=(7, 4))
    plt.plot(sgd_loss, label="SGD")
    plt.plot(adam_loss, label="Adam")
    plt.xlabel("Step")
    plt.ylabel("MSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(folder / "sgd_vs_adam.png")
    plt.close()

    path = folder / "excitement_model.pt"
    torch.save(adam_model.state_dict(), path)
    loaded = ExcitementClassifier()
    loaded.load_state_dict(torch.load(path, weights_only=True))
    loaded.eval()
    with torch.no_grad():
        before = adam_model(features)
        after = loaded(features)
    gap = (before - after).abs().max().item()
    print(f"Save/load max difference: {gap:.6f}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    gpu_model = ExcitementClassifier().to(device)
    gpu_model.load_state_dict(loaded.state_dict())
    with torch.no_grad():
        gpu_out = gpu_model(features.to(device)).cpu()
    gpu_gap = (after - gpu_out).abs().max().item()
    print(f"CPU vs {device} max difference: {gpu_gap:.6f}")
