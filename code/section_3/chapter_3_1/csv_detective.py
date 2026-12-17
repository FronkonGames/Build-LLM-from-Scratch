"""Quest 3.1: CSV Detective

Read a CSV with plain Python and Pandas, then compare.
"""

import csv
import pandas as pd
from pathlib import Path


def create_sample_csv():
    """Write a tiny dataset if it doesn't exist."""
    path = Path("games.csv")
    if path.exists():
        return

    lines = [
        "name,hours_played,rating",
        "Stardew Valley,120,9",
        "Dark Souls,80,8",
        "Tetris,200,10",
        "Celeste,45,9",
        "Hades,60,10",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    print("Created games.csv")


def analyze_with_plain_python():
    """Read CSV using the standard library."""
    with open("games.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    total_rating = 0
    perfect_games = []
    for row in rows:
        rating = int(row["rating"])
        total_rating += rating
        if rating == 10:
            perfect_games.append(row["name"])

    average = total_rating / len(rows)
    print(f"[Plain Python] Average rating: {average:.1f}")
    print(f"[Plain Python] Perfect games: {perfect_games}")
    return rows


def analyze_with_pandas():
    """Read CSV using Pandas."""
    df = pd.read_csv("games.csv")

    average = df["rating"].mean()
    perfect = df[df["rating"] == 10]["name"].to_list()

    print(f"[Pandas] Average rating: {average:.1f}")
    print(f"[Pandas] Perfect games: {perfect}")
    return df


def save_names(df):
    """Save just the names as a plain .txt file."""
    with open("names_only.txt", "w", encoding="utf-8") as f:
        for name in df["name"]:
            f.write(name + "\n")
    print("Saved names_only.txt")


if __name__ == "__main__":
    create_sample_csv()
    print()

    analyze_with_plain_python()
    print()

    df = analyze_with_pandas()
    print()

    save_names(df)
