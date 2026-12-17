# Quest 5.3: Package the model for reuse
# A small command-line tool around the checkpoint Quest 4.4 saved 📦
#
# Run from your project folder (the one with artifacts/ from Quest 4.4):
#   uv run python generate.py --name "Turnip Valley" --start "a cozy farming game where"
#   uv run python generate.py --preset horror --count 3
#   uv run python generate.py --count 5 --save        # five brand-new games, saved to outputs/
# Needs blurb_tools.py (Chapter 5.0) and train_blurb.py (Quest 4.4) next to it.

import argparse
import sys
import time
from pathlib import Path

try:
    from blurb_tools import load_blurb, generate
except ModuleNotFoundError:  # running from the book's repository
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chapter_5_0"))
    from blurb_tools import load_blurb, generate

# Challenge 1: presets are just a name, a start and sampling settings with a nickname
PRESETS = {
    "cozy": dict(name="Turnip Valley", start="a cozy farming game where", temperature=0.7, top_k=40),
    "horror": dict(name="Hollow Ward", start="a horror game where", temperature=0.8, top_k=40),
    "chaotic": dict(name="", start="", temperature=1.2, top_p=0.95),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Blurb: write Steam games from your own checkpoint")
    parser.add_argument("--name", default="", help="game name (empty: Blurb invents one)")
    parser.add_argument("--start", default="", help="first words of the blurb (needs --name)")
    parser.add_argument("--preset", choices=PRESETS, help="cozy, horror or chaotic")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40, help="0 turns it off")
    parser.add_argument("--top-p", type=float, default=1.0, help="1.0 turns it off")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--count", type=int, default=1, help="how many games to write")
    parser.add_argument("--seed", type=int, default=None, help="same seed, same games")
    parser.add_argument("--checkpoint", default="artifacts", help="folder with model.pt and tokenizer.json")
    parser.add_argument("--save", action="store_true", help="also write them to outputs/<time>.txt")
    args = parser.parse_args()

    settings = dict(name=args.name, start=args.start, temperature=args.temperature,
                    top_k=args.top_k, top_p=args.top_p)
    if args.preset:
        settings = {"top_k": 0, "top_p": 1.0, **PRESETS[args.preset]}

    if not (Path(args.checkpoint) / "model.pt").exists():
        raise SystemExit(f"No model.pt in '{args.checkpoint}/'. Run Quest 4.4 (train_blurb.py) first.")
    model, tokenizer = load_blurb(args.checkpoint)

    games = []
    for i in range(args.count):
        seed = None if args.seed is None else args.seed + i  # one seed per game, so they differ
        games.append(generate(model, tokenizer, max_tokens=args.max_new_tokens, seed=seed, **settings))
    for game in games:
        print(game)

    if args.save:  # Challenge 2: timestamped output files
        Path("outputs").mkdir(exist_ok=True)
        path = Path("outputs") / time.strftime("%Y%m%d-%H%M%S.txt")
        path.write_text("\n".join(games) + "\n", encoding="utf-8")
        print(f"💾 Saved to {path}")


if __name__ == "__main__":
    main()
