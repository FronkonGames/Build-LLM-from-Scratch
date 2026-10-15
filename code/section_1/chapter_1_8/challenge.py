"""Quest 1.8 Challenge Yourself.

Nudge a line toward lower loss, fit a plane, then grid-search noisy dots.
"""

import random

from line_fitter import data, loss


def nudge_line(dataset, step=0.1, rounds=40):
    """Start at m = 0, b = 0. Step toward whichever neighbor has less loss."""
    m = 0.0
    b = 0.0
    for _ in range(rounds):
        current = loss(dataset, m, b)
        candidates = [
            (m + step, b),
            (m - step, b),
            (m, b + step),
            (m, b - step),
        ]
        best_m, best_b = m, b
        best_loss = current
        for trial_m, trial_b in candidates:
            trial_loss = loss(dataset, trial_m, trial_b)
            if trial_loss < best_loss:
                best_loss = trial_loss
                best_m, best_b = trial_m, trial_b
        if (best_m, best_b) == (m, b):
            break
        m, b = best_m, best_b
    return m, b, loss(dataset, m, b)


def plane_loss(dataset, m1, m2, b):
    total = 0.0
    for hours, difficulty, true_score in dataset:
        predicted = m1 * hours + m2 * difficulty + b
        total += (predicted - true_score) ** 2
    return total


def nudge_plane(dataset, step=0.1, rounds=50):
    m1, m2, b = 0.0, 0.0, 0.0
    for _ in range(rounds):
        current = plane_loss(dataset, m1, m2, b)
        candidates = [
            (m1 + step, m2, b),
            (m1 - step, m2, b),
            (m1, m2 + step, b),
            (m1, m2 - step, b),
            (m1, m2, b + step),
            (m1, m2, b - step),
        ]
        best = (m1, m2, b, current)
        for trial in candidates:
            trial_loss = plane_loss(dataset, *trial)
            if trial_loss < best[3]:
                best = (*trial, trial_loss)
        if best[:3] == (m1, m2, b):
            break
        m1, m2, b = best[:3]
    return m1, m2, b, plane_loss(dataset, m1, m2, b)


def noisy_line(true_m, true_b, count=20):
    dots = []
    for index in range(count):
        hours = 0.5 + index * 0.4
        noise = random.uniform(-0.5, 0.5)
        dots.append((hours, true_m * hours + true_b + noise))
    return dots


def grid_search(dataset):
    best = (0.0, 0.0, float("inf"))
    m_value = 0.0
    while m_value <= 3.0:
        b_value = 0.0
        while b_value <= 3.0:
            current = loss(dataset, m_value, b_value)
            if current < best[2]:
                best = (m_value, b_value, current)
            b_value = round(b_value + 0.2, 10)
        m_value = round(m_value + 0.2, 10)
    return best


if __name__ == "__main__":
    m, b, line_error = nudge_line(data)
    print(f"Nudged line: m={m:.1f}, b={b:.1f}, loss={line_error:.2f}")

    plane_data = [
        (1, 1, 2.5),
        (2, 3, 5.0),
        (3, 2, 6.0),
        (4, 4, 8.5),
        (5, 1, 8.0),
    ]
    m1, m2, plane_b, plane_error = nudge_plane(plane_data)
    print(
        f"Plane: {m1:.1f} * hours + {m2:.1f} * difficulty + {plane_b:.1f}"
        f"  (loss {plane_error:.2f})"
    )

    true_m, true_b = 1.6, 0.8
    random.seed(1)
    dots = noisy_line(true_m, true_b)
    found_m, found_b, found_loss = grid_search(dots)
    print(f"True slope {true_m}, grid search found {found_m:.1f} (b={found_b:.1f}, loss={found_loss:.2f})")
