# Quest 5.0: Generate five different game pitches
# One prompt, many sampling settings, compared side by side 🎮
#
# Run from your project folder (the one with artifacts/ from Quest 4.4):
#   uv run python generate_pitches.py
# Needs blurb_tools.py (Chapter 5.0) and train_blurb.py (Quest 4.4) next to it.

import sys
from pathlib import Path

try:
    from blurb_tools import load_blurb, generate
except ModuleNotFoundError:  # running from the book's repository
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from blurb_tools import load_blurb, generate

NAME = "Ashen Crown"                    # the game we ask Blurb to describe
START = "a dark fantasy game where"     # the first words of its blurb, same for every run

# Each setting: (label, temperature, top_k, top_p). Same seed for all, so only the knobs change.
SETTINGS = [
    ("greedy", 0.0, 0, 1.0),
    ("safe", 0.5, 0, 1.0),
    ("top-k 40", 0.8, 40, 1.0),
    ("top-p 0.9", 0.8, 0, 0.9),
    ("hot", 1.3, 0, 1.0),
    ("chaotic", 2.0, 0, 1.0),
]
SEED = 8


def describe(label: str, temperature: float, top_k: int, top_p: float) -> str:
    """The settings helper from Challenge 3: say exactly how a sample was made."""
    return f"{label:9} (T={temperature}, top_k={top_k or 'off'}, top_p={top_p})"


if __name__ == "__main__":
    try:
        model, tokenizer = load_blurb("artifacts")
    except FileNotFoundError:
        raise SystemExit("No artifacts/ folder here. Run Quest 4.4 (train_blurb.py) first.")

    print(f"🎮 FIVE (AND ONE MORE) PITCHES FOR: {NAME} | {START} ...\n")
    for label, temperature, top_k, top_p in SETTINGS:
        pitch = generate(model, tokenizer, NAME, START, temperature=temperature,
                         top_k=top_k, top_p=top_p, seed=SEED)
        print(describe(label, temperature, top_k, top_p))
        print(f"   {pitch}\n")

    print("📝 Note: greedy writes the same pitch whatever the seed. T=0.8 with top-k or top-p")
    print("   stays on topic and still surprises. From T=1.3 up, Blurb starts inventing words.")
