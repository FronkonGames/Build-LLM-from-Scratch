# Quest 4.1: A tiny recurrent memory (numpy only, no PyTorch needed)
#
# The task: read a sequence like "C" + "dbca...ab" and, at the very end,
# say whether the FIRST letter was C or X. Everything in between is noise.
# A recurrent net has to carry that first letter in its hidden state the
# whole way. We make the gap longer and watch the memory fade.

import numpy as np

HIDDEN = 32             # size of the memory vector h
GAPS = [1, 3, 5, 10, 20, 40]
FILLER = "abcd"         # noise letters between the first letter and the end
SYMBOLS = "CX" + FILLER

rng = np.random.default_rng(0)

# Recurrent weights. We keep them FIXED and random (a trick called an
# "echo state network") and only train the readout W_y at the end. The memory
# mechanics are the same as in a fully trained RNN, and we skip backprop through time.
W_x = rng.standard_normal((HIDDEN, len(SYMBOLS))) * 0.5
W_h = rng.standard_normal((HIDDEN, HIDDEN))
W_h *= 0.9 / max(abs(np.linalg.eigvals(W_h)))   # keep the loop stable: memory decays slowly
b = np.zeros(HIDDEN)


def one_hot(ch: str) -> np.ndarray:
    v = np.zeros(len(SYMBOLS))
    v[SYMBOLS.index(ch)] = 1.0
    return v


def final_memory(sequence: str) -> np.ndarray:
    """The recurrent crawl: one character at a time, same weights every step."""
    h = np.zeros(HIDDEN)
    for ch in sequence:
        h = np.tanh(W_x @ one_hot(ch) + W_h @ h + b)
    return h


def make_examples(gap: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """count sequences of the form first letter + gap noise letters."""
    memories, labels = [], []
    for _ in range(count):
        first = rng.choice(["C", "X"])
        noise = "".join(rng.choice(list(FILLER), size=gap))
        memories.append(final_memory(first + noise))
        labels.append(1.0 if first == "C" else 0.0)
    return np.array(memories), np.array(labels)


def train_readout(H: np.ndarray, y: np.ndarray, steps: int = 2000, lr: float = 0.5) -> np.ndarray:
    """Logistic regression on the final memory: is the first letter C?"""
    w = np.zeros(HIDDEN + 1)
    Hb = np.hstack([H, np.ones((len(H), 1))])          # extra column for a bias
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Hb @ w)))                 # sigmoid
        w -= lr * Hb.T @ (p - y) / len(y)               # gradient of the log loss
    return w


def accuracy(w: np.ndarray, H: np.ndarray, y: np.ndarray) -> float:
    Hb = np.hstack([H, np.ones((len(H), 1))])
    return float(np.mean(((Hb @ w) > 0) == (y == 1)))


print("🧠 HOW FAR DOES THE MEMORY REACH?")
print("=" * 44)
print(" gap   example sequence         test accuracy")
for gap in GAPS:
    H_train, y_train = make_examples(gap, 2000)
    H_test, y_test = make_examples(gap, 500)
    w = train_readout(H_train, y_train)
    example = "C" + "".join(rng.choice(list(FILLER), size=min(gap, 20)))
    example += "..." if gap > 20 else ""
    print(f" {gap:>3}   {example:<24} {accuracy(w, H_test, y_test):6.1%}")

print("\n50% means pure guessing: the first letter has faded out of the memory.")
