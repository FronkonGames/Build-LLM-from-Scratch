"""Quest 2.2: The Gradient Machine

Build a complete autograd engine and use it to train a neuron.
"""

import math


class Value:
    """A scalar value that tracks its computation graph for automatic differentiation."""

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

    def log(self):
        return Value(math.log(self.data), (self,), (1 / self.data,))

    def relu(self):
        return Value(max(0, self.data), (self,), (float(self.data > 0),))

    def __neg__(self):
        return self * -1

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * other ** -1

    def __rtruediv__(self, other):
        return other * self ** -1

    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)

        build_topo(self)
        self.grad = 1
        for v in reversed(topo):
            for child, lg in zip(v._children, v._local_grads):
                child.grad += lg * v.grad

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"


def sigmoid(x):
    """Sigmoid activation using Value operations."""
    return ((-x).exp() + 1) ** -1


def test_basic_gradients():
    """Verify the engine with a known example."""
    a = Value(2.0)
    b = Value(3.0)
    c = a * b
    L = c + a
    L.backward()

    assert abs(a.grad - 4.0) < 1e-6, f"Expected a.grad=4.0, got {a.grad}"
    assert abs(b.grad - 2.0) < 1e-6, f"Expected b.grad=2.0, got {b.grad}"
    print("Basic gradient test PASSED: a.grad=4.0, b.grad=2.0")


def train_neuron():
    """Train a two-input neuron using autograd and SGD."""
    data = [
        ([3.0, 3.0], 1.0),
        ([0.0, 3.0], 0.0),
        ([2.0, 2.0], 1.0),
        ([0.0, 2.0], 0.0),
        ([1.0, 4.0], 0.0),
        ([3.0, 1.0], 1.0),
    ]

    w1 = Value(0.1)
    w2 = Value(0.1)
    b = Value(0.0)
    params = [w1, w2, b]
    lr = 0.5

    print("\n=== Training with Autograd + SGD ===")
    for step in range(100):
        total_loss = Value(0.0)
        for features, target in data:
            x1 = Value(features[0])
            x2 = Value(features[1])
            pred = sigmoid(x1 * w1 + x2 * w2 + b)
            total_loss = total_loss + (pred - target) ** 2

        avg_loss = total_loss * (1 / len(data))
        avg_loss.backward()

        for p in params:
            p.data -= lr * p.grad
            p.grad = 0

        if step % 20 == 0 or step == 99:
            print(f"  Step {step:3d}: w1={w1.data:.3f} w2={w2.data:.3f} "
                  f"b={b.data:.3f} loss={avg_loss.data:.4f}")

    print("\nPredictions after training:")
    for features, target in data:
        x1 = Value(features[0])
        x2 = Value(features[1])
        pred = sigmoid(x1 * w1 + x2 * w2 + b)
        label = "action" if target == 1.0 else "calm"
        print(f"  {features} -> {pred.data:.3f} (target: {target}, {label})")


if __name__ == "__main__":
    test_basic_gradients()
    train_neuron()
