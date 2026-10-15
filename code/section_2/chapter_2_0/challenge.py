"""Quest 2.0, Challenge Yourself.

A third feature (a digit in the title), a two-layer network on those
three inputs, and one table comparing the neuron with the network.
"""

from first_neuron import layer, neuron, sigmoid


def contains_number(name: str) -> float:
    """1 if the name has a digit, else 0."""
    return 1.0 if any(char.isdigit() for char in name) else 0.0


def excitement_scorer(action_words: float, word_count: float, has_number: float) -> float:
    """Three-feature excitement score, from 0 to 1.

    Action words push the score up, long names pull it down, and a digit
    in the title adds a smaller bump. Names without a digit match the
    two-feature scorer in first_neuron.py.
    """
    weights = [2.0, -0.5, 1.0]
    bias = -1.0
    raw = neuron([action_words, word_count, has_number], weights, bias)
    return sigmoid(raw)


def tiny_network(inputs: list[float]) -> float:
    """Two layers: 3 inputs -> 3 hidden neurons -> 1 output.

    inputs are [action_words, word_count, contains_number].
    """
    hidden_weights = [
        [2.0, -0.5, 1.0],
        [-1.0, 1.5, 0.5],
        [0.5, 0.5, 0.8],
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
        ("Raid Zone 2",               2, 3),
    ]

    print(f"{'Game':<30} {'Neuron':>8} {'Network':>8}")
    print("-" * 48)
    for name, action, words in games:
        has_number = contains_number(name)
        features = [float(action), float(words), has_number]
        neuron_score = excitement_scorer(action, words, has_number)
        network_score = tiny_network(features)
        print(f"{name:<30} {neuron_score:8.3f} {network_score:8.3f}")
