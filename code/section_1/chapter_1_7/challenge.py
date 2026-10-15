"""Quest 1.7 Challenge Yourself.

Word counts for a list of game names, three charts, and a progress bar.
Charts are saved as PNG files so the script can finish on its own.
"""

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm


NAMES = [
    "Echoes of the Hollow Crown",
    "Sunridge Farm Stories",
    "Velocity Prime",
    "Skyglass Metropolis",
    "Forgotten Spires Chronicles",
    "Lanternfish Lake",
    "Shockdrop Arena",
    "Shadowfall The Last Stand",
    "Echoes of the Void",
    "Starlight Rift Origins",
]


def analyze_names(names: list[str]) -> dict:
    """Count words, then mean, median, and std of those counts."""
    frequencies: Counter[str] = Counter()
    words_per_name = []
    character_lengths = []

    for name in tqdm(names, desc="Reading names"):
        words = [word.strip(".,!?;:'\"").lower() for word in name.split()]
        words = [word for word in words if word]
        frequencies.update(words)
        words_per_name.append(len(words))
        character_lengths.append(len(name))

    counts = np.array(list(frequencies.values()), dtype=float)
    return {
        "frequencies": dict(frequencies),
        "stats": {
            "mean": float(np.mean(counts)),
            "median": float(np.median(counts)),
            "std": float(np.std(counts)),
        },
        "top_words": frequencies.most_common(20),
        "words_per_name": words_per_name,
        "name_lengths": character_lengths,
    }


def visualize_analysis(analysis: dict, folder: Path) -> None:
    """Bar chart, length histogram, and cumulative word coverage."""
    folder.mkdir(parents=True, exist_ok=True)

    top = analysis["top_words"]
    words, counts = zip(*top) if top else ([], [])
    plt.figure(figsize=(10, 5))
    plt.barh(list(words)[::-1], list(counts)[::-1], color="steelblue")
    plt.title("Top words")
    plt.tight_layout()
    plt.savefig(folder / "top_words.png")
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.hist(analysis["name_lengths"], bins=8, color="skyblue", edgecolor="black")
    plt.title("Name lengths")
    plt.xlabel("Characters")
    plt.tight_layout()
    plt.savefig(folder / "name_lengths.png")
    plt.close()

    ordered = sorted(analysis["frequencies"].values(), reverse=True)
    total = sum(ordered) or 1
    coverage = np.cumsum(ordered) / total * 100
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(coverage) + 1), coverage, color="purple")
    plt.title("Cumulative word coverage")
    plt.xlabel("Words, most common first")
    plt.ylabel("Coverage %")
    plt.tight_layout()
    plt.savefig(folder / "coverage.png")
    plt.close()


if __name__ == "__main__":
    analysis = analyze_names(NAMES)
    stats = analysis["stats"]
    print(
        f"Word-count mean {stats['mean']:.2f}, "
        f"median {stats['median']:.2f}, "
        f"std {stats['std']:.2f}"
    )
    out = Path(__file__).with_name("charts")
    visualize_analysis(analysis, out)
    print(f"Saved charts in {out}")
