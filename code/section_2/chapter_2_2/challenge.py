"""Quest 2.2 Challenge Yourself.

relu and log gradients, Adam against SGD, a numerical check of every
gradient, and a three-input neuron.
"""

import math

from autograd_engine import Value, sigmoid


def grad_of(start, forward, eps=1e-6):
    """Analytical grad from backward(), and a bump-and-measure estimate."""
    node = Value(start)
    out = forward(node)
    out.backward()
    analytical = node.grad

    plus = forward(Value(start + eps)).data
    minus = forward(Value(start - eps)).data
    estimate = (plus - minus) / (2 * eps)
    return analytical, estimate


def sgd_step(params, lr):
    for param in params:
        param.data -= lr * param.grad
        param.grad = 0


def adam_step(params, moments, step, lr=0.05):
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for index, param in enumerate(params):
        m, v = moments[index]
        m = beta1 * m + (1 - beta1) * param.grad
        v = beta2 * v + (1 - beta2) * (param.grad ** 2)
        m_hat = m / (1 - beta1 ** step)
        v_hat = v / (1 - beta2 ** step)
        param.data -= lr * m_hat / (math.sqrt(v_hat) + eps)
        param.grad = 0
        moments[index] = (m, v)


def loss_on(data, weights, bias):
    total = Value(0.0)
    for features, target in data:
        raw = bias
        for feature, weight in zip(features, weights):
            raw = raw + Value(feature) * weight
        pred = sigmoid(raw)
        total = total + (pred - target) ** 2
    return total * (1 / len(data))


def run(data, optimizer, steps=80, lr=0.5):
    width = len(data[0][0])
    weights = [Value(0.1) for _ in range(width)]
    bias = Value(0.0)
    params = weights + [bias]
    moments = [(0.0, 0.0) for _ in params]
    last = None
    for step in range(1, steps + 1):
        last = loss_on(data, weights, bias)
        last.backward()
        if optimizer == "adam":
            adam_step(params, moments, step, lr=0.1)
        else:
            sgd_step(params, lr)
    return last.data, [weight.data for weight in weights]


if __name__ == "__main__":
    print(f"{'op':<8} {'analytical':>12} {'numerical':>12}")
    for name, start, forward in (
        ("relu", 2.0, lambda node: node.relu()),
        ("log", 4.0, lambda node: node.log()),
    ):
        analytical, estimate = grad_of(start, forward)
        print(f"{name:<8} {analytical:12.6f} {estimate:12.6f}")

    a = Value(2.0)
    b = Value(3.0)
    loss = a * b + a
    loss.backward()
    print()
    print(f"{'param':<6} {'backward':>10} {'numerical':>12}")
    for label, node, bump in (
        ("a", a, 1e-6),
        ("b", b, 1e-6),
    ):
        # Rebuild the same graph with one input shifted.
        def graph(a_data, b_data):
            aa, bb = Value(a_data), Value(b_data)
            out = aa * bb + aa
            return out.data

        base_a, base_b = 2.0, 3.0
        if label == "a":
            estimate = (graph(base_a + bump, base_b) - graph(base_a - bump, base_b)) / (2 * bump)
        else:
            estimate = (graph(base_a, base_b + bump) - graph(base_a, base_b - bump)) / (2 * bump)
        print(f"{label:<6} {node.grad:10.4f} {estimate:12.6f}")

    pairs = [
        ([3.0, 3.0], 1.0),
        ([0.0, 3.0], 0.0),
        ([2.0, 2.0], 1.0),
        ([0.0, 2.0], 0.0),
    ]
    sgd_loss, _ = run(pairs, "sgd")
    adam_loss, _ = run(pairs, "adam")
    print()
    print(f"SGD loss after 80 steps:  {sgd_loss:.4f}")
    print(f"Adam loss after 80 steps: {adam_loss:.4f}")

    triples = [
        ([3.0, 3.0, 0.0], 1.0),
        ([0.0, 3.0, 0.0], 0.0),
        ([2.0, 2.0, 1.0], 1.0),
        ([0.0, 2.0, 0.0], 0.0),
        ([1.0, 4.0, 1.0], 0.0),
        ([3.0, 1.0, 0.0], 1.0),
    ]
    _, learned = run(triples, "sgd", steps=120, lr=0.5)
    names = ["action words", "word count", "has digit"]
    print()
    for name, weight in zip(names, learned):
        print(f"  {name:<14} {weight:+.3f}")
    winner = names[max(range(len(learned)), key=lambda i: abs(learned[i]))]
    print(f"Largest weight: {winner}")
