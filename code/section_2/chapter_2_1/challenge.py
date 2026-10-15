"""Quest 2.1 Challenge Yourself.

Three learning rates, noisy targets, a numerical gradient check,
and the learned line drawn through the data.
"""

import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gradient_descent import mse, numerical_gradient, predict


def train_quiet(data, lr, steps):
    w, b = 0.0, 0.0
    losses = []
    for _ in range(steps):
        grad_w = 0.0
        grad_b = 0.0
        predictions = []
        targets = []
        for x, target in data:
            pred = predict(x, w, b)
            error = pred - target
            predictions.append(pred)
            targets.append(target)
            grad_w += 2 * error * x
            grad_b += 2 * error
        n = len(data)
        w -= lr * (grad_w / n)
        b -= lr * (grad_b / n)
        losses.append(mse(predictions, targets))
    return w, b, losses


def analytical_gradients(data, w, b):
    grad_w = 0.0
    grad_b = 0.0
    for x, target in data:
        error = predict(x, w, b) - target
        grad_w += 2 * error * x
        grad_b += 2 * error
    n = len(data)
    return grad_w / n, grad_b / n


if __name__ == "__main__":
    data = [
        (1.0, 3.0),
        (2.0, 5.0),
        (3.0, 7.0),
        (4.0, 9.0),
        (5.0, 11.0),
    ]

    print("Analytical vs numerical gradients at w=0, b=0")
    print(f"{'param':<6} {'analytical':>12} {'numerical':>12}")
    anal_w, anal_b = analytical_gradients(data, 0.0, 0.0)
    # One-point numerical check, then the average, so the two columns match.
    num_w = sum(numerical_gradient(x, 0.0, 0.0, target, "w") for x, target in data) / len(data)
    num_b = sum(numerical_gradient(x, 0.0, 0.0, target, "b") for x, target in data) / len(data)
    print(f"{'w':<6} {anal_w:12.6f} {num_w:12.6f}")
    print(f"{'b':<6} {anal_b:12.6f} {num_b:12.6f}")

    folder = Path(__file__).parent
    plt.figure(figsize=(8, 4))
    for lr in (0.001, 0.01, 0.1):
        _, _, history = train_quiet(data, lr, 200)
        plt.plot(history, label=f"lr={lr}")
        final = history[-1]
        if final > 1e6:
            print(f"lr={lr}: diverged (loss {final:.2e})")
        else:
            print(f"lr={lr}: final loss {final:.4f}")
    plt.xlabel("Step")
    plt.ylabel("MSE")
    plt.title("Three learning rates")
    plt.legend()
    plt.yscale("log")
    plt.tight_layout()
    plt.savefig(folder / "learning_rates.png")
    plt.close()

    random.seed(1)
    noisy = [(x, target + random.uniform(-0.4, 0.4)) for x, target in data]
    clean_w, clean_b, clean_losses = train_quiet(data, 0.01, 200)
    noisy_w, noisy_b, noisy_losses = train_quiet(noisy, 0.01, 200)
    print(f"Clean final loss {clean_losses[-1]:.4f}")
    print(f"Noisy final loss {noisy_losses[-1]:.4f}")

    plt.figure(figsize=(6, 4))
    plt.scatter([x for x, _ in data], [y for _, y in data], label="Data", zorder=3)
    xs = [i * 0.1 for i in range(0, 60)]
    plt.plot(xs, [predict(x, clean_w, clean_b) for x in xs], color="red", label="Learned line")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.tight_layout()
    plt.savefig(folder / "learned_line.png")
    plt.close()
    print(f"Learned line: y = {clean_w:.3f}x + {clean_b:.3f}")
