# Quest 3.2: Find the weirdest game names
# Practice with pandas filtering 🎮

from __future__ import annotations

from pathlib import Path

import pandas as pd

GAMES_PATH = Path("data/processed/games.txt")  # written in Chapter 3.2, Section 5

UNUSUAL_TERMS = [
    "simulator",
    "eldritch",
    "goat",
    "potato",
    "chicken",
    "zombie",
    "vr",
    "clicker",
    "toilet",
    "cat",
]


def compute_weirdness_score(name: str) -> int:
    """
    Give a game name a playful weirdness score.

    The rules are intentionally simple and explainable.
    """
    words = name.lower().split()
    score = 0

    for term in UNUSUAL_TERMS:
        if term in words:
            score += 3

    if len(name) < 5:
        score += 2
    if len(name) > 70:
        score += 2

    punctuation_count = sum(1 for char in name if char in "!?:")
    score += punctuation_count

    uppercase_words = [word for word in name.split() if word.isupper() and len(word) > 1]
    score += len(uppercase_words) * 2

    return score


def load_games() -> pd.DataFrame:
    """Load the cleaned games from Chapter 3.2, or the raw games.json as a fallback."""
    if GAMES_PATH.exists():
        rows = [line.rstrip("\n").split("\t") for line in GAMES_PATH.open(encoding="utf-8")]
        return pd.DataFrame(rows, columns=["name", "description"])

    import json

    print("No games.txt yet, loading the raw data/games.json...")
    with open("data/games.json", encoding="utf-8") as f:
        games = json.load(f)
    return pd.DataFrame(
        {"name": game["name"], "description": game["short_description"]}
        for game in games.values()
    )


if __name__ == "__main__":
    df = load_games()
    df["weirdness_score"] = df["name"].apply(compute_weirdness_score)

    weirdest = df.sort_values("weirdness_score", ascending=False, kind="stable").head(5)

    print("🔮 WEIRDEST GAME NAMES")
    print("=" * 50)
    for _, row in weirdest.iterrows():
        print(f"\n🎮 {row['name']} | score={row['weirdness_score']}")
        print(f"   {str(row['description'])[:90]}...")
