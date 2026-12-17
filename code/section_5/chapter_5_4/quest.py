# Quest 5.4: Launch the final idea generator
# Cozy, dark and weird presets, a few candidates each, saved as a Markdown showcase 🏆
#
# Run from your project folder (the one with artifacts/ from Quest 4.4):
#   uv run python quest.py
# Needs blurb_tools.py (Chapter 5.0) and train_blurb.py (Quest 4.4) next to it.

import sys
from pathlib import Path

try:
    from blurb_tools import load_blurb, generate
except ModuleNotFoundError:  # running from the book's repository
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chapter_5_0"))
    from blurb_tools import load_blurb, generate

SHOWCASE = {
    "cozy": dict(name="Lantern Bakery", start="a cozy game where", temperature=0.7, top_k=40),
    "dark": dict(name="The Drowned Choir", start="a dark", temperature=0.8, top_k=40),
    "weird": dict(name="Vending Machine Prophet", start="", temperature=1.0, top_p=0.95),
}
CANDIDATES = 4


if __name__ == "__main__":
    try:
        model, tokenizer = load_blurb("artifacts")
    except FileNotFoundError:
        raise SystemExit("No artifacts/ folder here. Run Quest 4.4 (train_blurb.py) first.")

    lines = ["# Blurb showcase", ""]
    for mood, settings in SHOWCASE.items():
        print(f"🎮 {mood.upper()}")
        lines += [f"## {mood.title()}", ""]
        for seed in range(CANDIDATES):
            game = generate(model, tokenizer, seed=seed, **settings)
            print(f"   {game}")
            lines.append(f"- {game}")
        print()
        lines.append("")

    Path("showcase.md").write_text("\n".join(lines), encoding="utf-8")
    print("💾 Saved showcase.md. Pick your favourite of each mood and keep the command:")
    print("   uv run python quest.py")
