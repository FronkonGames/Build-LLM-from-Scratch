# Chapter 3.2 in one script: data/games.json -> data/processed/games.txt
# The same steps as the chapter, without the exploring: download, clean, filter, deduplicate, save.
# Use it if you want to jump ahead to training (Chapter 4.4) without building the file by hand.
#
#   uv run python code/section_3/chapter_3_2/prepare_games.py     (from the repository root)
#
# Needs: pandas, tqdm, huggingface_hub. Takes a few minutes; the near-duplicate pass is the slow part.

import json
import re
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
from tqdm import tqdm

RAW_PATH = Path("data/games.json")
OUT_PATH = Path("data/processed/games.txt")

REPLACEMENTS = {
    "\u2019": "'", "\u2018": "'",      # curly single quotes
    "\u201c": '"', "\u201d": '"',      # curly double quotes
    "\u2014": "-", "\u2013": "-",      # long and medium dashes
    "\u2026": "...",                    # ellipsis character
    "\u00a0": " ", "\u3000": " ",      # non-breaking and wide spaces
}


def clean_text(text) -> str:
    """Strip HTML tags and entities, swap fancy punctuation for plain, tidy the spaces."""
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&[a-zA-Z]+;", " ", text)
    text = re.sub(r"&#\d+;", " ", text)
    for fancy, plain in REPLACEMENTS.items():
        text = text.replace(fancy, plain)
    return re.sub(r"\s+", " ", text).strip()


def ascii_ratio(text: str) -> float:
    return sum(char.isascii() for char in text) / len(text) if text else 0.0


def template_of(name: str, description: str) -> str:
    """The blurb in lowercase, with the game's own name swapped for a marker."""
    return description.lower().replace(name.lower(), "<name>")


def is_near_duplicate(a: str, b: str, threshold: float = 0.9) -> bool:
    matcher = SequenceMatcher(None, a, b)
    return (matcher.real_quick_ratio() > threshold
            and matcher.quick_ratio() > threshold
            and matcher.ratio() > threshold)


def main() -> None:
    if not RAW_PATH.exists():
        from huggingface_hub import hf_hub_download
        print("Downloading games.json from Hugging Face (about 1 GB)...")
        hf_hub_download("FronkonGames/steam-games-dataset", "games.json",
                        repo_type="dataset", local_dir="data")

    with open(RAW_PATH, encoding="utf-8") as f:
        games = json.load(f)
    df = pd.DataFrame({"name": g["name"], "description": g["short_description"]} for g in games.values())
    print(f"Original:          {len(df):>7,} games")

    tqdm.pandas(desc="Cleaning")
    df["name"] = df["name"].progress_apply(clean_text)
    df["description"] = df["description"].progress_apply(clean_text)

    df = df[~df["name"].str.endswith("Playtest")]
    df = df[df["name"].str.len().between(3, 100)]
    df = df[df["description"].str.len() >= 40]
    print(f"After junk rows:   {len(df):>7,}")

    df = df[df["name"].str.isascii()]
    df = df[df["description"].apply(ascii_ratio) >= 0.98].copy()
    df["description"] = df["description"].apply(lambda t: "".join(c for c in t if c.isascii()))
    print(f"After English:     {len(df):>7,}")

    df = df.drop_duplicates(subset="name", keep="first")
    df = df[df["description"].str.len() >= 40]
    print(f"After duplicates:  {len(df):>7,}")

    df["template"] = [template_of(n, d) for n, d in zip(df["name"], df["description"])]
    df["opening"] = df["template"].str.split().str[:4].str.join(" ")
    keep = []
    for _, group in tqdm(df.groupby("opening", sort=False), desc="Near-duplicates"):
        kept_texts = []
        for index, text in zip(group.index, group["template"]):
            if not any(is_near_duplicate(text, other) for other in kept_texts):
                kept_texts.append(text)
                keep.append(index)
    df = df.loc[sorted(keep)]
    print(f"After near-dups:   {len(df):>7,}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for name, description in zip(df["name"], df["description"]):
            f.write(f"{name}\t{description}\n")
    print(f"Saved {len(df):,} games to {OUT_PATH} ({OUT_PATH.stat().st_size / 1024 / 1024:.1f} MB)")


if __name__ == "__main__":
    main()
