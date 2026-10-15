"""Quest 2.4 Challenge Yourself.

Count genres two ways, reread the name list backwards, and merge two CSVs.
"""

import csv
from pathlib import Path

import pandas as pd


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["name", "hours_played", "rating", "genre"],
        )
        writer.writeheader()
        writer.writerows(rows)


def count_genres_python(path):
    counts = {}
    with open(path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            genre = row["genre"]
            counts[genre] = counts.get(genre, 0) + 1
    return counts


def merge_python(left_path, right_path):
    with open(left_path, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    with open(right_path, encoding="utf-8") as handle:
        rows.extend(csv.DictReader(handle))
    return rows


if __name__ == "__main__":
    folder = Path(__file__).parent
    games = folder / "games_genre.csv"
    write_csv(games, [
        {"name": "Stardew Valley", "hours_played": 120, "rating": 9, "genre": "Simulation"},
        {"name": "Dark Souls", "hours_played": 80, "rating": 8, "genre": "RPG"},
        {"name": "Tetris", "hours_played": 200, "rating": 10, "genre": "Puzzle"},
        {"name": "Celeste", "hours_played": 45, "rating": 9, "genre": "Platformer"},
        {"name": "Hades", "hours_played": 60, "rating": 10, "genre": "RPG"},
    ])

    print("Plain Python:", count_genres_python(games))
    print("Pandas:", pd.read_csv(games)["genre"].value_counts().to_dict())

    names_path = folder / "names_only.txt"
    names_path.write_text(
        "\n".join(pd.read_csv(games)["name"]) + "\n",
        encoding="utf-8",
    )
    names = [line.strip() for line in names_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    print("Reverse alpha:")
    for name in sorted(names, reverse=True):
        print(f"  {name}")

    part1 = folder / "games_part1.csv"
    part2 = folder / "games_part2.csv"
    write_csv(part1, [
        {"name": "Stardew Valley", "hours_played": 120, "rating": 9, "genre": "Simulation"},
        {"name": "Dark Souls", "hours_played": 80, "rating": 8, "genre": "RPG"},
    ])
    write_csv(part2, [
        {"name": "Hades", "hours_played": 60, "rating": 10, "genre": "RPG"},
    ])
    merged_rows = merge_python(part1, part2)
    merged = pd.concat([pd.read_csv(part1), pd.read_csv(part2)], ignore_index=True)
    print("Plain Python rows:", len(merged_rows))
    print("Pandas rows:", len(merged))
    print(merged["name"].tolist())
