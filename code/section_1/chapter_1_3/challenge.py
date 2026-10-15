"""Quest 1.3 Challenge Yourself.

A tiny catalog: add a game, find a genre, collect tags, pick the top rating.
"""

games = [
    {"name": "Dark Souls", "genre": "RPG", "rating": 9.2, "tags": ["difficult", "fantasy"]},
    {"name": "Stardew Valley", "genre": "Simulation", "rating": 9.5, "tags": ["relaxing", "farming"]},
]


def add_game(catalog, name, genre, rating, tags):
    catalog.append({
        "name": name,
        "genre": genre,
        "rating": rating,
        "tags": list(tags),
    })


def find_by_genre(catalog, genre):
    return [game for game in catalog if game["genre"] == genre]


def get_all_tags(catalog):
    return {tag for game in catalog for tag in game["tags"]}


def get_top_rated(catalog):
    return max(catalog, key=lambda game: game["rating"])


if __name__ == "__main__":
    add_game(games, "Hades", "Action", 9.7, ["roguelike", "mythology"])

    print("RPG:")
    for game in find_by_genre(games, "RPG"):
        print(f"  {game['name']}")

    print("Tags:", ", ".join(sorted(get_all_tags(games))))

    top = get_top_rated(games)
    print(f"Top rated: {top['name']} ({top['rating']})")
