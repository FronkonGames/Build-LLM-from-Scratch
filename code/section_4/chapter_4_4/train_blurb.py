# Quest 4.4: Train Blurb and watch the loss
# The real thing: games.txt -> BPE tokenizer -> Blurb -> trained checkpoint 🎮
#
# Run from your project folder (the one with data/processed/games.txt from Chapter 3.2).
# If artifacts/tokenizer.json from Chapter 3.5 is there, it is loaded; otherwise it is trained here.
#   uv run python train_blurb.py                  # picks "gpu" if you have CUDA, else "laptop"
#   uv run python train_blurb.py --config laptop  # force the small CPU-friendly run
#
# Needs: torch, tokenizers below 1.0, matplotlib  (uv pip install torch "tokenizers<1" matplotlib)
# Writes: artifacts/model.pt, artifacts/tokenizer.json,
#         artifacts/train_history.json, artifacts/loss.png

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

GAMES_PATH = Path("data/processed/games.txt")
OUT_DIR = Path("artifacts")

# Two presets. "laptop" finishes in about 15 to 30 minutes on a laptop CPU.
# "gpu" is a bigger model that needs a CUDA graphics card (about 6 minutes on an RTX 5070 Ti).
CONFIGS = {
    "laptop": dict(embed_dim=128, num_heads=4, num_layers=4, dropout=0.0,
                   batch_size=32, num_steps=5000, lr=1e-3),
    "gpu":    dict(embed_dim=256, num_heads=8, num_layers=6, dropout=0.1,
                   batch_size=64, num_steps=15000, lr=6e-4),
}
CONTEXT_SIZE = 128    # tokens the model sees at once; 99.99% of our games fit in it
VOCAB_SIZE = 4000     # BPE vocabulary size
SPECIALS = ["<UNK>", "<BOS>", "<SEP>", "<EOS>"]


# ===== Model (the same Blurb as Chapter 4.3) =====



class BlurbTransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.norm1 = nn.LayerNorm(embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )
        self.dropout = nn.Dropout(dropout)

        # Zero-init the last layer of each branch: every block starts as "do nothing"
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.zeros_(self.ff[2].weight)
        nn.init.zeros_(self.ff[2].bias)

    def forward(self, x, attn_mask=None, past_kv=None):
        B, T, C = x.shape
        h = self.norm1(x)

        q = self.q_proj(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        if past_kv is not None:  # KV cache (Section 10): glue on the earlier keys and values
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)

        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask, float("-inf"))
        weights = self.dropout(F.softmax(scores, dim=-1))
        attn_out = (weights @ v).transpose(1, 2).contiguous().view(B, T, C)

        x = x + self.dropout(self.out_proj(attn_out))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x, (k, v)


class Blurb(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 4,
        block_size: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.block_size = block_size

        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(block_size, embed_dim)

        self.blocks = nn.ModuleList([
            BlurbTransformerBlock(embed_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

        self.ln_f = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight  # weight tying

        # Start the embeddings small, like GPT-2 (Section 8 explains why)
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        nn.init.normal_(self.position_embedding.weight, std=0.02)

    def forward(self, idx, past_kv=None):
        B, T = idx.shape
        start = past_kv[0][0].shape[2] if past_kv is not None else 0
        positions = torch.arange(start, start + T, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)

        # No mask needed with a cache: we feed one new token, and it may see all earlier ones
        attn_mask = None
        if past_kv is None:
            attn_mask = torch.triu(torch.ones(T, T, device=idx.device), diagonal=1).bool()

        new_kv = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, attn_mask=attn_mask, past_kv=past_kv[i] if past_kv else None)
            new_kv.append(kv)

        logits = self.lm_head(self.ln_f(x))
        return logits, new_kv

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ===== Data: games.txt -> BPE tokens =====

def load_games() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Read games.txt and split it 90/10 by game, exactly like Chapter 3.5."""
    if not GAMES_PATH.exists():
        raise SystemExit(f"Missing {GAMES_PATH}. Run the Chapter 3.2 code first, it writes this file.")
    lines = GAMES_PATH.read_text(encoding="utf-8").splitlines()
    games = [tuple(line.split("\t")) for line in lines]
    random.seed(42)
    random.shuffle(games)
    cut = int(len(games) * 0.9)
    return games[:cut], games[cut:]


def train_tokenizer(train_games: list[tuple[str, str]]) -> Tokenizer:
    """Train a BPE tokenizer on the training games only (Chapter 3.4, at library speed)."""
    tokenizer = Tokenizer(models.BPE(unk_token="<UNK>"))
    tokenizer.normalizer = normalizers.Lowercase()       # same choice as our MiniTokenizer
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()  # spaces become a visible marker
    tokenizer.decoder = decoders.Metaspace()               # ...and turn back into spaces
    trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=SPECIALS,
                                  min_frequency=2, show_progress=False)
    tokenizer.train_from_iterator((f"{name} {description}" for name, description in train_games),
                                  trainer=trainer)
    return tokenizer


def get_tokenizer(train_games: list[tuple[str, str]]) -> Tokenizer:
    """Load the tokenizer Chapter 3.5 saved, or train it if it isn't there yet."""
    path = OUT_DIR / "tokenizer.json"
    if path.exists():
        print(f"Loading the tokenizer from {path}")
        return Tokenizer.from_file(str(path))
    return train_tokenizer(train_games)


def encode_games(tokenizer: Tokenizer, games: list[tuple[str, str]]) -> torch.Tensor:
    """Turn every game into <BOS> name <SEP> description <EOS> and glue them into one stream."""
    bos, sep, eos = (tokenizer.token_to_id(t) for t in ["<BOS>", "<SEP>", "<EOS>"])
    names = tokenizer.encode_batch([name for name, _ in games])
    descriptions = tokenizer.encode_batch([description for _, description in games])
    stream = []
    for name, description in zip(names, descriptions):
        stream += [bos] + name.ids + [sep] + description.ids + [eos]
    return torch.tensor(stream, dtype=torch.long)


def sample_batch(stream: torch.Tensor, batch_size: int, device: torch.device):
    """Pick random windows from the stream: inputs, and the same windows shifted by one."""
    starts = torch.randint(0, len(stream) - CONTEXT_SIZE - 1, (batch_size,))
    x = torch.stack([stream[i : i + CONTEXT_SIZE] for i in starts])
    y = torch.stack([stream[i + 1 : i + CONTEXT_SIZE + 1] for i in starts])
    return x.to(device), y.to(device)


# ===== Training helpers =====

@torch.no_grad()
def estimate_loss(model: Blurb, stream: torch.Tensor, batch_size: int,
                  device: torch.device, batches: int = 20) -> float:
    """Average loss over a few random batches (one batch alone is too noisy)."""
    model.eval()
    losses = []
    for _ in range(batches):
        x, y = sample_batch(stream, batch_size, device)
        logits, _ = model(x)
        losses.append(F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).item())
    model.train()
    return sum(losses) / len(losses)


def title_case(text: str) -> str:
    """Capitalize the first letter of each word. Unlike str.title(), leaves "witch's" alone."""
    return " ".join(word[:1].upper() + word[1:] for word in text.split())


@torch.no_grad()
def generate(model: Blurb, tokenizer: Tokenizer, device: torch.device,
             temperature: float = 0.8, top_k: int = 40, max_tokens: int = 120) -> str:
    """Start from <BOS>, sample one token at a time, stop at <EOS>. Uses the KV cache."""
    model.eval()
    bos, sep, eos = (tokenizer.token_to_id(t) for t in ["<BOS>", "<SEP>", "<EOS>"])
    ids = [bos]
    logits, kv = model(torch.tensor([ids], device=device))
    for _ in range(max_tokens):
        probs = F.softmax(logits[0, -1] / temperature, dim=-1)
        top_probs, top_ids = probs.topk(top_k)
        next_id = top_ids[torch.multinomial(top_probs, 1)].item()
        if next_id == eos or len(ids) >= CONTEXT_SIZE:
            break
        ids.append(next_id)
        logits, kv = model(torch.tensor([[next_id]], device=device), past_kv=kv)
    model.train()
    if sep not in ids:
        return title_case(tokenizer.decode(ids[1:])) + " | (no description)"
    cut = ids.index(sep)
    name = title_case(tokenizer.decode(ids[1:cut]))
    description = tokenizer.decode(ids[cut + 1 :]).strip()
    return f"{name} | {description}"


def save_plot(history: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 4))
    plt.plot(history["step"], history["train_loss"], label="train")
    plt.plot(history["step"], history["val_loss"], label="validation")
    plt.xlabel("Step")
    plt.ylabel("Cross-entropy loss")
    plt.title("Training Blurb")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "loss.png", dpi=150)


# ===== Main =====

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parser = argparse.ArgumentParser(description="Train Blurb on Steam games.")
    parser.add_argument("--config", choices=list(CONFIGS),
                        default="gpu" if device.type == "cuda" else "laptop")
    args = parser.parse_args()
    cfg = CONFIGS[args.config]
    torch.manual_seed(42)

    # --- Data ---
    train_games, val_games = load_games()
    tokenizer = get_tokenizer(train_games)
    train_stream = encode_games(tokenizer, train_games)
    val_stream = encode_games(tokenizer, val_games)

    # --- Model and optimizer ---
    model = Blurb(vocab_size=tokenizer.get_vocab_size(), embed_dim=cfg["embed_dim"],
                  num_heads=cfg["num_heads"], num_layers=cfg["num_layers"],
                  block_size=CONTEXT_SIZE, dropout=cfg["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.95))

    num_steps = cfg["num_steps"]
    warmup_steps = num_steps // 20

    def lr_lambda(step: int) -> float:
        """Warm up linearly, then glide down along half a cosine wave."""
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / (num_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    print(f"🔥 TRAINING Blurb ({args.config} config on {device})")
    print("=" * 50)
    print(f"Train games:   {len(train_games):,}   Validation games: {len(val_games):,}")
    print(f"Vocabulary:    {tokenizer.get_vocab_size():,} BPE tokens")
    print(f"Train tokens:  {len(train_stream):,}   Validation tokens: {len(val_stream):,}")
    print(f"Parameters:    {model.count_parameters():,}")
    print(f"Steps:         {num_steps:,} x {cfg['batch_size']} windows of {CONTEXT_SIZE} tokens")
    print()

    # --- Training loop ---
    history = {"step": [], "train_loss": [], "val_loss": [], "lr": []}
    eval_every = num_steps // 10
    start = time.time()
    for step in range(num_steps + 1):
        if step % eval_every == 0:
            train_loss = estimate_loss(model, train_stream, cfg["batch_size"], device)
            val_loss = estimate_loss(model, val_stream, cfg["batch_size"], device)
            lr = optimizer.param_groups[0]["lr"]
            for key, value in zip(history, [step, train_loss, val_loss, lr]):
                history[key].append(value)
            print(f"step {step:>6,}  train {train_loss:.3f}  val {val_loss:.3f}  "
                  f"lr {lr:.5f}  {time.time() - start:5.0f}s")
        if step == num_steps:
            break

        x, y = sample_batch(train_stream, cfg["batch_size"], device)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # safety rail
        optimizer.step()
        scheduler.step()

    # --- Save everything Section 5 needs ---
    OUT_DIR.mkdir(exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": num_steps,
        "vocab_size": tokenizer.get_vocab_size(),
        "config": {"embed_dim": cfg["embed_dim"], "num_heads": cfg["num_heads"],
                   "num_layers": cfg["num_layers"], "block_size": CONTEXT_SIZE},
    }, OUT_DIR / "model.pt")
    tokenizer.save(str(OUT_DIR / "tokenizer.json"))
    (OUT_DIR / "train_history.json").write_text(json.dumps(history), encoding="utf-8")
    save_plot(history)
    print(f"\n✅ Saved model, tokenizer, history and loss plot to {OUT_DIR}/")

    # --- Smoke test: five brand-new games ---
    print("\n🎮 FIVE NEW GAMES")
    torch.manual_seed(7)
    for _ in range(5):
        print(" ", generate(model, tokenizer, device))
