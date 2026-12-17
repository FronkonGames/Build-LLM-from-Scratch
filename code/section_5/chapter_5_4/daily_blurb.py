# Quest 5.4, bonus mission: daily_blurb.py, one Blurb game a day on Bluesky 🦋
# Generate candidates, filter them, format the best one and (only if you ask) post it.
#
# Run from your project folder (artifacts/ from Quest 4.4, data/processed/games.txt from 3.2):
#   uv run python daily_blurb.py --dry-run     # generate, filter and print; posts nothing
#   uv run python daily_blurb.py --post        # really post it (needs the two variables below)
#
# Posting needs:  uv pip install atproto
#   BLUESKY_HANDLE        your handle, for example yourname.bsky.social
#   BLUESKY_APP_PASSWORD  an app password (Settings > Privacy and security > App passwords),
#                         never your real password, and never written inside this file
# Needs blurb_tools.py (Chapter 5.0) and train_blurb.py (Quest 4.4) next to it.

import argparse
import datetime
import json
import os
import re
import sys
from pathlib import Path

try:
    from blurb_tools import load_blurb, generate, tb
except ModuleNotFoundError:  # running from the book's repository
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chapter_5_0"))
    from blurb_tools import load_blurb, generate, tb

POSTED_PATH = Path("posted.json")   # every name we already posted, so the bot never repeats itself
MAX_CHARS = 300                     # Bluesky's limit for one post
CANDIDATES = 20
HASHTAGS = ["gamedev", "indiegame"]

# The dataset has adult games in it (Chapter 3.2 warned about it), so Blurb can write adult
# blurbs too. A word list is a blunt tool, but it catches the obvious cases. Add your own.
BLOCKLIST = {"sex", "sexy", "sexual", "nude", "nudity", "naked", "porn", "hentai", "erotic",
             "nsfw", "fetish", "lewd", "uncensored", "strip", "18+", "adult", "horny", "lust"}


def already_posted() -> set[str]:
    if POSTED_PATH.exists():
        return set(json.loads(POSTED_PATH.read_text(encoding="utf-8")))
    return set()


def sentence_case(text: str) -> str:
    """Blurb writes in lowercase (its tokenizer lowercases everything): capitalize each sentence."""
    return re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)


def format_post(game: str) -> str:
    name, _, blurb = game.partition(" | ")
    blurb = sentence_case(blurb)
    tags = " ".join(f"#{tag}" for tag in HASHTAGS)
    return f"🎮 {name}\n\n{blurb}\n\n{tags}"


def rejection(game: str, known_names: set[str], posted: set[str]) -> str | None:
    """Why this game must not be posted, or None if it passes every filter."""
    name, _, blurb = game.partition(" | ")
    words = re.findall(r"[a-z0-9+']+", game.lower())
    pairs = list(zip(words, words[1:]))
    if len(format_post(game)) > MAX_CHARS:
        return "too long"
    if name.lower() in known_names:
        return "real game name"
    if name.lower() in posted:
        return "already posted"
    if len(pairs) - len(set(pairs)) > 1:
        return "repeats itself"
    if BLOCKLIST & set(words):
        return "blocked word"
    if len(blurb.split()) < 8 or not blurb.rstrip().endswith((".", "!", "?")):
        return "unfinished"
    return None


def pick_today(model, tokenizer, known_names: set[str], posted: set[str], day: int) -> str | None:
    for i in range(CANDIDATES):
        game = generate(model, tokenizer, temperature=0.9, top_p=0.95, seed=day * 100 + i)
        reason = rejection(game, known_names, posted)
        print(f"  {'OK  ' if reason is None else 'skip'} {reason or '':15} {game[:38]}")
        if reason is None:
            return game
    return None


def post_to_bluesky(game: str) -> None:
    from atproto import Client, client_utils  # imported here so --dry-run works without it

    handle = os.environ.get("BLUESKY_HANDLE")
    password = os.environ.get("BLUESKY_APP_PASSWORD")
    if not handle or not password:
        raise SystemExit("Set BLUESKY_HANDLE and BLUESKY_APP_PASSWORD first.")

    name, _, blurb = game.partition(" | ")
    text = client_utils.TextBuilder().text(f"🎮 {name}\n\n{sentence_case(blurb)}\n\n")
    for i, tag in enumerate(HASHTAGS):  # tags built this way become clickable on Bluesky
        text.tag(f"#{tag}", tag)
        if i < len(HASHTAGS) - 1:
            text.text(" ")

    client = Client()
    client.login(handle, password)
    client.send_post(text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Post one Blurb game a day to Bluesky")
    parser.add_argument("--dry-run", action="store_true", help="generate and filter, post nothing (the default)")
    parser.add_argument("--post", action="store_true", help="really post the chosen game")
    parser.add_argument("--day", type=int, default=None, help="day number for the seeds (default: today)")
    args = parser.parse_args()

    day = args.day if args.day is not None else datetime.date.today().toordinal()
    model, tokenizer = load_blurb("artifacts")
    train_games, val_games = tb.load_games()
    known_names = {name.lower() for name, _ in train_games + val_games}
    posted = already_posted()

    print(f"🎲 Day {day}: up to {CANDIDATES} candidates")
    game = pick_today(model, tokenizer, known_names, posted, day)
    if game is None:
        raise SystemExit("No candidate passed the filters today. Try again tomorrow, or loosen them.")

    print(f"\n📝 Today's post ({len(format_post(game))} of {MAX_CHARS} characters):\n")
    print(format_post(game))

    if not args.post:
        print("\n(dry run: nothing was posted. Add --post to publish it.)")
        return
    post_to_bluesky(game)
    posted.add(game.partition(" | ")[0].lower())
    POSTED_PATH.write_text(json.dumps(sorted(posted), indent=2), encoding="utf-8")
    print("\n🦋 Posted.")


if __name__ == "__main__":
    main()
