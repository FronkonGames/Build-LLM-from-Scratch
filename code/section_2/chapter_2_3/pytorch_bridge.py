"""Quest 2.3: The PyTorch Bridge

Train the same game-name classifier in PyTorch and compare with our from-scratch version.
"""

import math
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


# ---- From-scratch autograd engine (Chapter 1b.2) ----

class Value:
    def __init__(self, data, children=(), local_grads=()):
        self.data = data
        self.grad = 0
        self._children = children
        self._local_grads = local_grads

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, n):
        return Value(self.data ** n, (self,), (n * self.data ** (n - 1),))

    def exp(self):
        out = math.exp(self.data)
        return Value(out, (self,), (out,))

    def __neg__(self):
        return self * -1

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-other)

    def __rmul__(self, other):
        return self * other

    def backward(self):
        topo, visited = [], set()
        def build(v):
            if v not in visited:
                visited.add(v)
                for c in v._children:
                    build(c)
                topo.append(v)
        build(self)
        self.grad = 1
        for v in reversed(topo):
            for c, lg in zip(v._children, v._local_grads):
                c.grad += lg * v.grad


# ---- PyTorch model ----

class ExcitementClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 4),
            nn.ReLU(),
            nn.Linear(4, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


def train_pytorch(model, X, y, lr=0.05, steps=200):
    """Train model and return loss history."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    losses = []

    for step in range(steps):
        predictions = model(X)
        loss = loss_fn(predictions, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        if step % 40 == 0 or step == steps - 1:
            print(f"  Step {step:3d}: loss = {loss.item():.4f}")

    return losses


def verify_gradients():
    """Confirm our engine matches PyTorch on the same computation."""
    print("=== Gradient Verification ===")

    # Our engine
    a_ours = Value(2.0)
    b_ours = Value(3.0)
    c_ours = a_ours * b_ours
    L_ours = c_ours + a_ours
    L_ours.backward()

    # PyTorch
    a_pt = torch.tensor(2.0, requires_grad=True)
    b_pt = torch.tensor(3.0, requires_grad=True)
    c_pt = a_pt * b_pt
    L_pt = c_pt + a_pt
    L_pt.backward()

    print(f"  a.grad -> ours: {a_ours.grad:.1f}, PyTorch: {a_pt.grad.item():.1f}")
    print(f"  b.grad -> ours: {b_ours.grad:.1f}, PyTorch: {b_pt.grad.item():.1f}")
    match = (abs(a_ours.grad - a_pt.grad.item()) < 1e-6 and
             abs(b_ours.grad - b_pt.grad.item()) < 1e-6)
    print(f"  Match: {'YES' if match else 'NO'}")
    print()


if __name__ == "__main__":
    verify_gradients()

    X = torch.tensor([
        [3.0, 3.0],
        [0.0, 3.0],
        [2.0, 2.0],
        [0.0, 2.0],
        [1.0, 4.0],
        [3.0, 1.0],
    ])
    y = torch.tensor([[1.0], [0.0], [1.0], [0.0], [0.0], [1.0]])

    names = [
        "Battle Strike Force", "Cozy Garden Nights", "Turbo Arena",
        "Quiet Pond", "Word Puzzle Extreme", "War Command"
    ]

    # Train with SGD and Adam, compare
    print("=== Training with SGD ===")
    model_sgd = ExcitementClassifier()
    losses_sgd = train_pytorch(model_sgd, X, y, lr=0.05, steps=200)

    print("\n=== Training with Adam ===")
    model_adam = ExcitementClassifier()
    losses_adam = train_pytorch(model_adam, X, y, lr=0.05, steps=200)

    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(losses_sgd, label="SGD", color="blue")
    axes[0].plot(losses_adam, label="Adam", color="red")
    axes[0].set_title("SGD vs Adam Loss Curves")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("MSE Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Final predictions
    with torch.no_grad():
        preds = model_adam(X)
    axes[1].barh(names, [p.item() for p in preds], color=["#FF6B6B" if t == 1 else "#4ECDC4" for t in y])
    axes[1].set_title("Predictions (Adam)")
    axes[1].set_xlabel("Score")
    axes[1].axvline(x=0.5, color="gray", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("pytorch_bridge_results.png", dpi=150)
    plt.show()

    # Save and reload
    torch.save(model_adam.state_dict(), "excitement_model.pt")
    loaded = ExcitementClassifier()
    loaded.load_state_dict(torch.load("excitement_model.pt"))
    loaded.eval()
    with torch.no_grad():
        preds_loaded = loaded(X)
    print("\n=== Save/Load Verification ===")
    for name, p1, p2 in zip(names, preds, preds_loaded):
        print(f"  {name:25s} original={p1.item():.4f} loaded={p2.item():.4f}")
