"""Quest 2.0: The First Neuron

Build a neuron from scratch and rate game names by excitement.
"""

import math


def neuron(inputs: list[float], weights: list[float], bias: float) -> float:
    """Compute weighted sum + bias."""
    total = 0.0
    for x, w in zip(inputs, weights):
        total += x * w
    total += bias
    return total


def sigmoid(x: float) -> float:
    """Squash any number into (0, 1)."""
    return 1 / (1 + math.exp(-x))


def relu(x: float) -> float:
    """Return x if positive, else 0."""
    return max(0.0, x)


def excitement_scorer(action_words: float, word_count: float) -> float:
    """Rate a game name's excitement from 0 to 1."""
    weights = [2.0, -0.5]
    bias = -1.0
    raw = neuron([action_words, word_count], weights, bias)
    return sigmoid(raw)


def layer(inputs: list[float],
          weight_sets: list[list[float]],
          biases: list[float],
          activation) -> list[float]:
    """Run multiple neurons on the same inputs."""
    outputs = []
    for weights, bias in zip(weight_sets, biases):
        raw = neuron(inputs, weights, bias)
        outputs.append(activation(raw))
    return outputs


def tiny_network(inputs: list[float]) -> float:
    """Two-layer network: 2 inputs -> 3 hidden -> 1 output."""
    hidden_weights = [
        [2.0, -0.5],
        [-1.0, 1.5],
        [0.5, 0.5],
    ]
    hidden_biases = [-1.0, -2.0, -1.5]
    hidden_out = layer(inputs, hidden_weights, hidden_biases, sigmoid)

    output_weights = [[1.5, -0.5, 0.8]]
    output_biases = [-0.5]
    result = layer(hidden_out, output_weights, output_biases, sigmoid)
    return result[0]


if __name__ == "__main__":
    games = [
        ("Battle Strike Force",       3, 3),
        ("Cozy Garden Nights",        0, 3),
        ("Explosion Arena Turbo",     2, 3),
        ("Quiet Pond",                0, 2),
        ("War Thunder Assault Elite", 3, 4),
    ]

    print("=== Single Neuron Scores ===")
    for name, action, words in games:
        score = excitement_scorer(action, words)
        print(f"  {name:30s} -> {score:.3f}")

    print()
    print("=== Tiny Network Scores ===")
    for name, action, words in games:
        score = tiny_network([float(action), float(words)])
        print(f"  {name:30s} -> {score:.3f}")
