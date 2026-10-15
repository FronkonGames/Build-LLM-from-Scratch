"""Quest 1.8: The Warmer-Colder Line

Find the best-fit line for a toy dataset using grid search.
"""

import matplotlib.pyplot as plt


data = [
    (1, 2),
    (2, 4),
    (3, 5),
    (4, 7),
    (5, 8),
]


def model(hours, m, b):
    """Our adjustable prediction function."""
    return m * hours + b


def loss(dataset, m, b):
    """Sum of squared errors."""
    total = 0.0
    for hours_played, true_score in dataset:
        predicted = model(hours_played, m, b)
        error = (predicted - true_score) ** 2
        total += error
    return total


if __name__ == "__main__":
    # --- Grid search for best m and b ---
    best_m = 0.0
    best_b = 0.0
    best_loss = float("inf")

    for m in [0.5, 1.0, 1.5, 2.0, 2.5]:
        for b in [0.0, 0.5, 1.0, 1.5, 2.0]:
            current = loss(data, m, b)
            if current < best_loss:
                best_loss = current
                best_m = m
                best_b = b

    print(f"Best line: satisfaction = {best_m} * hours + {best_b}")
    print(f"Total loss: {best_loss:.2f}")

    # --- Plot dots and best line ---
    hours = [d[0] for d in data]
    scores = [d[1] for d in data]

    plt.scatter(hours, scores, label="Data", zorder=3)

    # Draw the fitted line across the full range
    x_line = [0, 6]
    y_line = [model(x, best_m, best_b) for x in x_line]
    plt.plot(x_line, y_line, color="red", label=f"Best fit (m={best_m}, b={best_b})")

    plt.xlabel("Hours Played")
    plt.ylabel("Satisfaction")
    plt.title("Finding a Line with Grid Search")
    plt.legend()
    plt.xlim(0, 6)
    plt.ylim(0, 10)
    plt.savefig("line_fit.png")
    plt.show()
