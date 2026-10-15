"""Quest 2.1: First Steps Downhill

Train a neuron using gradient descent and visualize the loss curve.
"""

import matplotlib.pyplot as plt


def predict(x: float, w: float, b: float) -> float:
    """Linear prediction: y = w*x + b."""
    return x * w + b


def squared_error(prediction: float, target: float) -> float:
    """Single-sample squared error."""
    return (prediction - target) ** 2


def mse(predictions: list[float], targets: list[float]) -> float:
    """Mean squared error across all samples."""
    total = sum((p - t) ** 2 for p, t in zip(predictions, targets))
    return total / len(predictions)


def train(data: list[tuple[float, float]],
          lr: float,
          steps: int) -> tuple[float, float, list[float]]:
    """
    Train w and b using gradient descent on y = w*x + b.
    Returns (final_w, final_b, loss_history).
    """
    w = 0.0
    b = 0.0
    losses = []

    for step in range(steps):
        total_loss = 0.0
        grad_w = 0.0
        grad_b = 0.0

        for x, target in data:
            pred = predict(x, w, b)
            error = pred - target
            total_loss += error ** 2
            grad_w += 2 * error * x
            grad_b += 2 * error

        n = len(data)
        avg_loss = total_loss / n
        grad_w /= n
        grad_b /= n

        w -= lr * grad_w
        b -= lr * grad_b
        losses.append(avg_loss)

        if step % 20 == 0 or step == steps - 1:
            print(f"Step {step:3d}: w={w:.4f}, b={b:.4f}, loss={avg_loss:.4f}")

    return w, b, losses


def numerical_gradient(x, w, b, target, param="w", eps=1e-5):
    """Check gradient numerically by bumping one parameter."""
    loss_orig = (predict(x, w, b) - target) ** 2
    if param == "w":
        loss_bump = (predict(x, w + eps, b) - target) ** 2
    else:
        loss_bump = (predict(x, w, b + eps) - target) ** 2
    return (loss_bump - loss_orig) / eps


if __name__ == "__main__":
    # Data following y = 2x + 1
    data = [
        (1.0, 3.0),
        (2.0, 5.0),
        (3.0, 7.0),
        (4.0, 9.0),
        (5.0, 11.0),
    ]

    print("=== Training ===")
    w, b, losses = train(data, lr=0.01, steps=200)
    print(f"\nLearned: y = {w:.4f}x + {b:.4f}")
    print(f"Actual:  y = 2.0000x + 1.0000")

    # Compare learning rates
    print("\n=== Learning Rate Comparison ===")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for lr, label, color in [(0.001, "lr=0.001", "blue"),
                              (0.01, "lr=0.01", "green"),
                              (0.05, "lr=0.05", "red")]:
        _, _, history = train(data, lr=lr, steps=200)
        axes[0].plot(history, label=label, color=color)

    axes[0].set_title("Loss Curves for Different Learning Rates")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("MSE Loss")
    axes[0].legend()
    axes[0].set_yscale("log")

    # Plot learned line vs data
    axes[1].scatter([d[0] for d in data], [d[1] for d in data],
                    color="blue", label="Data", zorder=5)
    xs = [i * 0.1 for i in range(0, 60)]
    ys = [predict(x, w, b) for x in xs]
    axes[1].plot(xs, ys, color="red", label=f"Learned: y={w:.2f}x+{b:.2f}")
    axes[1].set_title("Data vs Learned Line")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("gradient_descent_results.png", dpi=150)
    plt.show()
