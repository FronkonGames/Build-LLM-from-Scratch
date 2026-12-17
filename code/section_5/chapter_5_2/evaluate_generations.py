# Quest 5.2: Judge the model like a publisher
# Real samples, a five-part rubric, validation perplexity, a ranking and a CSV 📋
#
# Run from your project folder (artifacts/ from Quest 4.4, data/processed/games.txt from 3.2):
#   uv run python evaluate_generations.py
# Needs blurb_tools.py (Chapter 5.0) and train_blurb.py (Quest 4.4) next to it.
#
# The rubric below is automatic so the script runs on its own. Each score is a rough stand-in
# for a human judgment (1 = bad, 5 = great). Read the samples and overrule it: that is the job.

import csv
import math
import sys
from pathlib import Path

import torch

try:
    from blurb_tools import load_blurb, generate, tb
except ModuleNotFoundError:  # running from the book's repository
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chapter_5_0"))
    from blurb_tools import load_blurb, generate, tb

# Benchmark prompts: (name, start of blurb, words that prove the genre, words that prove the tone)
BENCHMARK = [
    ("Turnip Valley", "a cozy farming game where", ["farm", "crop", "harvest", "grow"], ["cozy", "relax", "charm", "peace"]),
    ("Hollow Ward", "a horror game where", ["horror", "escape", "surviv", "monster"], ["dark", "eerie", "terrif", "dread"]),
    ("Deck of Ruins", "a roguelike deckbuilder where", ["card", "deck", "run", "dungeon"], ["powerful", "strateg", "challeng", "epic"]),
]
SEEDS = [0, 1]


def score(text: str, start: str, genre_words: list[str], tone_words: list[str],
          train_names: set[str]) -> dict[str, int]:
    name, _, blurb = text.partition(" | ")
    written = blurb.split(start, 1)[-1].lower()
    words = written.split()
    pairs = list(zip(words, words[1:]))
    repeated = len(pairs) - len(set(pairs))  # word pairs used more than once
    return {
        "coherence": max(1, 5 - repeated),                                  # loops hurt coherence
        "genre_fit": min(5, 1 + 2 * sum(w in written for w in genre_words)),
        "originality": 3 + (name.lower() not in train_names) + (repeated == 0) - (len(words) < 8),
        "clarity": 5 if 8 <= len(words) <= 45 and written.rstrip().endswith((".", "!")) else 2,
        "tone": min(5, 1 + 2 * sum(w in written for w in tone_words)),
    }


if __name__ == "__main__":
    try:
        model, tokenizer = load_blurb("artifacts")
    except FileNotFoundError:
        raise SystemExit("No artifacts/ folder here. Run Quest 4.4 (train_blurb.py) first.")

    train_games, val_games = tb.load_games()  # the same 90/10 split Quest 4.4 trained on
    train_names = {name.lower() for name, _ in train_games}

    # Challenge 1: validation perplexity is exp(validation loss)
    torch.manual_seed(0)
    val_stream = tb.encode_games(tokenizer, val_games)
    val_loss = tb.estimate_loss(model, val_stream, 64, torch.device("cpu"), batches=20)
    print(f"📉 Validation loss {val_loss:.3f}, perplexity {math.exp(val_loss):.1f}\n")

    rows = []
    for name, start, genre_words, tone_words in BENCHMARK:
        for seed in SEEDS:
            text = generate(model, tokenizer, name, start, temperature=0.8, top_k=40, seed=seed)
            scores = score(text, start, genre_words, tone_words, train_names)
            rows.append({"sample": text, **scores, "total": sum(scores.values())})

    rows.sort(key=lambda row: row["total"], reverse=True)
    print("📋 PUBLISHER RANKING")
    print("=" * 60)
    for rank, row in enumerate(rows, 1):
        marks = " ".join(f"{key}={row[key]}" for key in ["coherence", "genre_fit", "originality", "clarity", "tone"])
        print(f"{rank}. total={row['total']:2}  {marks}")
        print(f"   {row['sample']}\n")

    # Challenge 3: the weakest rubric line across all samples is the biggest weakness
    criteria = ["coherence", "genre_fit", "originality", "clarity", "tone"]
    averages = {c: sum(row[c] for row in rows) / len(rows) for c in criteria}
    weakest = min(averages, key=averages.get)
    print("🩺 Diagnosis: averages " + ", ".join(f"{c} {v:.1f}" for c, v in averages.items()))
    print(f"   Biggest weakness: {weakest}.")

    # Challenge 4: save the table
    with open("evaluation.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["sample", *criteria, "total"])
        writer.writeheader()
        writer.writerows(rows)
    print("💾 Saved evaluation.csv")
