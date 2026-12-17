"""
Quest 6.1: Pretrain, Then Fine-Tune, in Small (optional, GPU recommended)

Blurb learns from about 6.8 million tokens of short Steam blurbs. The same Steam
pages also have a long "About This Game" text, about six times more words. This
script uses it the way big labs use the internet:

  1. Pretrain: read the long texts plus the blurbs, just predicting the next token.
  2. Fine-tune: keep training on the blurbs only, the task we actually care about.

Then it compares against a Blurb trained from scratch on the blurbs alone, with the
same tokenizer, the same validation games and the same measurement.

Put this file next to train_blurb.py from Quest 4.4, keep data/games.json (Chapter 3.2)
and data/processed/games.txt where they are, and run:
    uv run python pretrain_blurb.py               # 5.8M model, about an hour on an RTX 5070 Ti
    uv run python pretrain_blurb.py --config big  # 27M model, about an hour
"""

import argparse
import html
import json
import math
import re
import time
from difflib import SequenceMatcher
from pathlib import Path

import torch
import torch.nn.functional as F

try:
    import train_blurb as tb  # Quest 4.4: Blurb, the split, the tokenizer and the batches
except ModuleNotFoundError:  # running from the book's repository: use Quest 4.4's folder
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "section_4" / "chapter_4_4"))
    import train_blurb as tb

GAMES_JSON = Path("data/games.json")
ABOUT_PATH = Path("data/processed/about.txt")
OUT_DIR = Path("artifacts/pretrain")

CONFIGS = {
    "small": dict(embed_dim=256, num_heads=8, num_layers=6, dropout=0.1, lr=6e-4,
                  weight_decay=0.0, pretrain_steps=90_000, finetune_steps=20_000),
    "big":   dict(embed_dim=512, num_heads=8, num_layers=8, dropout=0.2, lr=3e-4,
                  weight_decay=0.1, pretrain_steps=55_000, finetune_steps=12_000),
}
BATCH_SIZE = 64
SCRATCH_STEPS = 24_000   # the from-scratch baseline
EVAL_EVERY = 2_000
EVAL_BATCHES = 100       # more batches than Quest 4.4: we compare small differences here
NAMES = ["Neon Samurai", "Cozy Cat Cafe", "Dungeon Accountant", "Space Pizza Delivery", "The Last Lighthouse"]

QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                        "\u2013": "-", "\u2014": "-", "\u2026": "..."})


# ===== 1. The extra text =====

def clean_html(text: str) -> str:
    """about_the_game is HTML: line breaks, lists, headings. Keep the words only."""
    text = re.sub(r"<\s*(br|/p|/li|/h\d|li)[^>]*>", " ", text or "", flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text).translate(QUOTES)
    return re.sub(r"\s+", " ", text).strip()


def ascii_ratio(text: str) -> float:
    return sum(c.isascii() for c in text) / max(len(text), 1)


def is_near_duplicate(a: str, b: str, threshold: float = 0.9) -> bool:
    matcher = SequenceMatcher(None, a, b)
    return (matcher.real_quick_ratio() > threshold
            and matcher.quick_ratio() > threshold
            and matcher.ratio() > threshold)


def build_about_file(train_games, val_games) -> None:
    """Write data/processed/about.txt: name<TAB>about text, training games only."""
    train_names = {name for name, _ in train_games}
    val_names = {name for name, _ in val_games}
    games = json.loads(GAMES_JSON.read_text(encoding="utf-8"))

    rows, skipped = [], dict(empty=0, not_english=0, too_short=0)
    for game in games.values():
        name = clean_html(game.get("name"))
        if name not in train_names or name in val_names:   # validation games stay out
            continue
        about = clean_html(game.get("about_the_game"))
        if not about:
            skipped["empty"] += 1
        elif ascii_ratio(about) < 0.98:
            skipped["not_english"] += 1
        elif len(about) < 200:
            skipped["too_short"] += 1
        else:
            rows.append((name, about))

    # Same near-duplicate idea as Chapter 3.2, on the first 500 characters
    kept, buckets = [], {}
    for name, about in rows:
        template = about.lower().replace(name.lower(), "<name>")[:500]
        bucket = buckets.setdefault(" ".join(template.split()[:4]), [])
        if not any(is_near_duplicate(template, other) for other in bucket):
            bucket.append(template)
            kept.append((name, about))

    ABOUT_PATH.write_text("\n".join(f"{n}\t{a}" for n, a in kept), encoding="utf-8")
    print(f"Skipped: {skipped['empty']} empty, {skipped['not_english']} not English, "
          f"{skipped['too_short']} too short, {len(rows) - len(kept)} near-duplicates")
    print(f"Kept {len(kept):,} texts, {sum(len(a) for _, a in kept) / 1e6:.0f} MB")


# ===== 2. Training =====

def blurb_val_loss(model, val_stream, device) -> float:
    """Always the same validation batches, so every run is measured the same way."""
    torch.manual_seed(1234)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return tb.estimate_loss(model, val_stream, BATCH_SIZE, device, EVAL_BATCHES)


def new_model(cfg, vocab_size, device):
    torch.manual_seed(42)
    return tb.Blurb(vocab_size, cfg["embed_dim"], cfg["num_heads"], cfg["num_layers"],
                    tb.CONTEXT_SIZE, cfg["dropout"]).to(device)


def run_phase(model, stream, val_stream, steps, lr, cfg, tag, device) -> float:
    """Train on random windows of `stream`, keep the weights with the best blurb validation loss."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                                   {"params": no_decay, "weight_decay": 0.0}],
                                  lr=lr, betas=(0.9, 0.95))
    warmup = max(steps // 50, 100)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s + 1) / warmup if s < warmup
                                                  else 0.5 * (1 + math.cos(math.pi * (s - warmup) / (steps - warmup))))
    best, start = float("inf"), time.time()
    for step in range(steps + 1):
        if step % EVAL_EVERY == 0:
            val = blurb_val_loss(model, val_stream, device)
            torch.manual_seed(step)
            mark = ""
            if val < best:
                best, mark = val, " *"
                torch.save(model.state_dict(), OUT_DIR / f"{tag}_best.pt")
            if step % (EVAL_EVERY * 5) == 0 or step == steps:
                print(f"{tag:<9} step {step:>6,}  blurb val {val:.3f}  {(time.time() - start) / 60:5.1f} min{mark}", flush=True)
        if step == steps:
            break
        x, y = tb.sample_batch(stream, BATCH_SIZE, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, _ = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
    model.load_state_dict(torch.load(OUT_DIR / f"{tag}_best.pt", weights_only=True))
    return best


@torch.no_grad()
def write_blurb(model, tokenizer, device, name: str = "") -> str:
    """Like Quest 4.4's generate, but it can start from a name we choose."""
    model.eval()
    bos, sep, eos = (tokenizer.token_to_id(t) for t in ["<BOS>", "<SEP>", "<EOS>"])
    ids = [bos] + (tokenizer.encode(name).ids + [sep] if name else [])
    logits, kv = model(torch.tensor([ids], device=device))
    while len(ids) < tb.CONTEXT_SIZE:
        probs = F.softmax(logits[0, -1] / 0.8, dim=-1)
        top_probs, top_ids = probs.topk(40)
        next_id = top_ids[torch.multinomial(top_probs, 1)].item()
        if next_id == eos:
            break
        ids.append(next_id)
        logits, kv = model(torch.tensor([[next_id]], device=device), past_kv=kv)
    if sep not in ids:
        return tb.title_case(tokenizer.decode(ids[1:])) + " | (no description)"
    cut = ids.index(sep)
    return f"{tb.title_case(tokenizer.decode(ids[1:cut]))} | {tokenizer.decode(ids[cut + 1:]).strip()}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=CONFIGS, default="small")
    parser.add_argument("--no-baseline", action="store_true", help="skip the from-scratch run")
    args = parser.parse_args()
    cfg = CONFIGS[args.config]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"🧪 PRETRAIN, THEN FINE-TUNE ({args.config} config on {device})")
    print("=" * 50)
    train_games, val_games = tb.load_games()
    if not ABOUT_PATH.exists():
        build_about_file(train_games, val_games)
    about_games = [tuple(line.split("\t", 1)) for line in ABOUT_PATH.read_text(encoding="utf-8").splitlines()]

    tokenizer = tb.get_tokenizer(train_games)            # the same tokenizer as Quest 4.4
    blurb_train = tb.encode_games(tokenizer, train_games)
    blurb_val = tb.encode_games(tokenizer, val_games)
    about_stream = tb.encode_games(tokenizer, about_games)
    mixed = torch.cat([about_stream, blurb_train])
    print(f"Blurb tokens: {len(blurb_train):,}   About tokens: {len(about_stream):,}")

    results = {}
    if not args.no_baseline:
        model = new_model(cfg, tokenizer.get_vocab_size(), device)
        print(f"Parameters: {model.count_parameters():,}\n")
        results["from scratch"] = run_phase(model, blurb_train, blurb_val, SCRATCH_STEPS, cfg["lr"], cfg, "scratch", device)

    model = new_model(cfg, tokenizer.get_vocab_size(), device)
    results["pretrained"] = run_phase(model, mixed, blurb_val, cfg["pretrain_steps"], cfg["lr"], cfg, "pretrain", device)
    results["fine-tuned"] = run_phase(model, blurb_train, blurb_val, cfg["finetune_steps"], cfg["lr"] / 3, cfg, "finetune", device)

    print("\n📊 BEST BLURB VALIDATION LOSS")
    for label, loss in results.items():
        print(f"  {label:<13} {loss:.3f}")

    print("\n🎮 NEW GAMES")
    torch.manual_seed(7)
    for _ in range(5):
        print("  " + write_blurb(model, tokenizer, device))
    for name in NAMES:
        print("  " + write_blurb(model, tokenizer, device, name))


if __name__ == "__main__":
    main()
