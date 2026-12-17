# Quest 6.0, part 1: Build a tiny expert router
# A toy Mixture-of-Experts demo without training 🎮

import numpy as np


class TinyExpert:
    def __init__(self, name: str, scale: float, bias: float) -> None:
        self.name = name
        self.scale = scale
        self.bias = bias

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return x * self.scale + self.bias


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max()
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum()


def route_token(token: np.ndarray, experts: list[TinyExpert], top_k: int = 2):
    # The router is just a toy scoring rule: experts that prefer the token's
    # average activation the most get selected.
    scores = np.array([
        token.mean() * (i + 1) - abs(token.std() - (0.2 * i))
        for i in range(len(experts))
    ])
    probs = softmax(scores)
    chosen = np.argsort(probs)[-top_k:][::-1]

    outputs = [experts[i](token) for i in chosen]
    merged = np.mean(outputs, axis=0)
    return chosen, probs, merged


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)

    experts = [
        TinyExpert("Expert_0", scale=0.9, bias=0.1),
        TinyExpert("Expert_1", scale=1.1, bias=-0.2),
        TinyExpert("Expert_2", scale=1.3, bias=0.0),
        TinyExpert("Expert_3", scale=0.7, bias=0.3),
    ]

    batch = np.array([
        [0.2, 0.4, 0.1, 0.3],
        [1.0, 0.9, 1.1, 0.8],
        [-0.2, 0.0, 0.3, -0.1],
    ])

    usage_counts = {expert.name: 0 for expert in experts}

    for token_id, token in enumerate(batch):
        chosen, probs, merged = route_token(token, experts, top_k=2)
        chosen_names = [experts[i].name for i in chosen]
        for name in chosen_names:
            usage_counts[name] += 1

        print(f"Token {token_id}: {token}")
        print(f"  Router probs:   {probs}")
        print(f"  Chosen experts: {chosen_names}")
        print(f"  Merged output:  {merged}")
        print()

    print("Expert usage summary")
    print("-" * 24)
    for name, count in usage_counts.items():
        print(f"{name:10} -> {count}")
