# Quest 5.1: Steer the model toward a genre
# Three prompt templates, the same sampling settings, a tiny genre-fit score 🧭
#
# Run from your project folder (the one with artifacts/ from Quest 4.4):
#   uv run python steer_generation.py
# Needs blurb_tools.py (Chapter 5.0) and train_blurb.py (Quest 4.4) next to it.

import sys
from pathlib import Path

try:
    from blurb_tools import load_blurb, generate
except ModuleNotFoundError:  # running from the book's repository
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chapter_5_0"))
    from blurb_tools import load_blurb, generate

# A template is a name plus the first words of the blurb, built from a tone and a genre.
TEMPLATE = "a {tone} {genre} game where"
TEMPLATES = [
    ("Turnip Valley", "cozy", "farming", ["farm", "crop", "harvest", "animal", "grow"]),
    ("Hollow Ward", "grim", "horror", ["horror", "dark", "terrif", "surviv", "escape"]),
    ("Deck of Ruins", "chaotic", "roguelike deckbuilder", ["card", "deck", "run", "dungeon", "synerg"]),
]
CANDIDATES = 10                       # Challenge 2: generate ten, keep the best two
SETTINGS = dict(temperature=0.8, top_k=40)


def repeats_too_much(text: str) -> bool:
    """Challenge 3: reject a blurb that uses the same word pair three times or more."""
    words = text.lower().split()
    pairs = list(zip(words, words[1:]))
    return any(pairs.count(pair) >= 3 for pair in set(pairs))


def genre_fit(text: str, keywords: list[str]) -> int:
    """How many of the genre's keywords show up in the part Blurb wrote itself."""
    return sum(keyword in text.lower() for keyword in keywords)


if __name__ == "__main__":
    try:
        model, tokenizer = load_blurb("artifacts")
    except FileNotFoundError:
        raise SystemExit("No artifacts/ folder here. Run Quest 4.4 (train_blurb.py) first.")

    averages = {}
    for name, tone, genre, keywords in TEMPLATES:
        start = TEMPLATE.format(tone=tone, genre=genre)
        print(f"🎮 {name} | {start} ...")
        scored = []
        for seed in range(CANDIDATES):
            text = generate(model, tokenizer, name, start, seed=seed, **SETTINGS)
            written = text.split(start, 1)[-1]  # only judge the words Blurb added
            if repeats_too_much(written):
                continue
            scored.append((genre_fit(written, keywords), text))
        scored.sort(key=lambda item: item[0], reverse=True)
        averages[start] = sum(score for score, _ in scored) / max(len(scored), 1)
        print(f"   kept {len(scored)} of {CANDIDATES}, average genre fit {averages[start]:.1f}")
        for score, text in scored[:2]:
            print(f"   [{score}] {text}")
        print()

    best = max(averages, key=averages.get)
    print(f"🏆 Strongest template: '{best}' (average genre fit {averages[best]:.1f}).")
    print("   Concrete genre words with their own vocabulary (crops, cards) steer harder than tone words.")
