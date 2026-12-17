# Quest 6.0, part 2: Simulate a hybrid sequence stack
# Three cheap local layers, then one global layer 🎮

import numpy as np


def local_mix(sequence: np.ndarray) -> np.ndarray:
    """Mix each position with its immediate neighbors."""
    output = sequence.copy()
    for i in range(len(sequence)):
        left = sequence[max(i - 1, 0)]
        center = sequence[i]
        right = sequence[min(i + 1, len(sequence) - 1)]
        output[i] = (left + center + right) / 3.0
    return output


def global_mix(sequence: np.ndarray) -> np.ndarray:
    """Mix every position with the sequence-wide average."""
    global_state = sequence.mean(axis=0, keepdims=True)
    return 0.5 * sequence + 0.5 * global_state


def print_stage(name: str, sequence: np.ndarray) -> None:
    print(name)
    print("-" * len(name))
    print(sequence)
    print()


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)

    seq = np.array([
        [1.0, 0.0],
        [0.8, 0.2],
        [0.1, 1.0],
        [0.0, 0.9],
        [0.5, 0.4],
    ])

    print_stage("Input sequence", seq)

    for layer_idx in range(1, 4):
        seq = local_mix(seq)
        print_stage(f"After local layer {layer_idx}", seq)

    seq = global_mix(seq)
    print_stage("After global layer", seq)
