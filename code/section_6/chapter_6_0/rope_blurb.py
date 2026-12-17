# Optional exercise, Chapter 6.0: Give Blurb RoPE
# Same Blurb, same data, same training as Quest 4.4, with one change: no position table,
# rotary position embeddings (RoPE) on the queries and keys instead.
#
# Run from your project folder (the one with data/processed/games.txt), on a GPU:
#   uv run python rope_blurb.py              # trains the RoPE Blurb (about 6 minutes)
#   uv run python rope_blurb.py --baseline   # trains the book's Blurb the same way, to compare
#
# Needs train_blurb.py (Quest 4.4) next to it. Saves nothing: it only measures.

import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import train_blurb as tb  # Quest 4.4: Blurb, the data and the training settings
except ModuleNotFoundError:  # running from the book's repository: use Quest 4.4's folder
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "section_4" / "chapter_4_4"))
    import train_blurb as tb


def rope_tables(head_dim: int, max_len: int, base: float = 10000.0):
    """One angle per position and per pair of dimensions: slow turns for some pairs, fast for others."""
    speeds = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(max_len).float(), speeds)   # (positions, head_dim / 2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):
    """Rotate each pair of numbers (x1, x2) in every head by its position's angle."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    rotated = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return rotated.flatten(-2)


class RopeBlock(tb.BlurbTransformerBlock):
    """Chapter 4.3's block, plus two lines: rotate q and k before comparing them."""

    def forward(self, x, attn_mask=None, past_kv=None, cos=None, sin=None):
        B, T, C = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)   # <- the RoPE part
        if past_kv is not None:  # cached keys were rotated when they were new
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


class RopeBlurb(tb.Blurb):
    """Blurb without the position table: positions live in the rotation now."""

    def __init__(self, vocab_size, embed_dim, num_heads, num_layers, block_size, dropout):
        super().__init__(vocab_size, embed_dim, num_heads, num_layers, block_size, dropout)
        del self.position_embedding                       # 128 x embed_dim parameters gone
        self.blocks = nn.ModuleList([RopeBlock(embed_dim, num_heads, dropout) for _ in range(num_layers)])
        cos, sin = rope_tables(embed_dim // num_heads, block_size)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, idx, past_kv=None):
        B, T = idx.shape
        start = past_kv[0][0].shape[2] if past_kv is not None else 0
        x = self.token_embedding(idx)                       # no position vector added
        cos, sin = self.cos[start:start + T], self.sin[start:start + T]
        attn_mask = None
        if past_kv is None:
            attn_mask = torch.triu(torch.ones(T, T, device=idx.device), diagonal=1).bool()
        new_kv = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, attn_mask, past_kv[i] if past_kv else None, cos, sin)
            new_kv.append(kv)
        return self.lm_head(self.ln_f(x)), new_kv


@torch.no_grad()
def fixed_val_loss(model, stream, device, batches=200, batch_size=64):
    """The same 200 validation batches every time, so two runs can be compared fairly."""
    g = torch.Generator().manual_seed(1234)
    model.eval()
    total = 0.0
    for _ in range(batches):
        starts = torch.randint(0, len(stream) - tb.CONTEXT_SIZE - 1, (batch_size,), generator=g)
        x = torch.stack([stream[i:i + tb.CONTEXT_SIZE] for i in starts]).to(device)
        y = torch.stack([stream[i + 1:i + tb.CONTEXT_SIZE + 1] for i in starts]).to(device)
        logits, _ = model(x)
        total += F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).item()
    model.train()
    return total / batches


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Blurb with RoPE and measure it")
    parser.add_argument("--baseline", action="store_true", help="train the book's Blurb instead")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = tb.CONFIGS["gpu"]
    train_games, val_games = tb.load_games()
    tokenizer = tb.get_tokenizer(train_games)
    train_stream = tb.encode_games(tokenizer, train_games)
    val_stream = tb.encode_games(tokenizer, val_games)

    torch.manual_seed(args.seed)
    model_class = tb.Blurb if args.baseline else RopeBlurb
    model = model_class(tokenizer.get_vocab_size(), cfg["embed_dim"], cfg["num_heads"],
                        cfg["num_layers"], tb.CONTEXT_SIZE, cfg["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.95))
    steps, warmup = cfg["num_steps"], cfg["num_steps"] // 20

    def lr_lambda(step: int) -> float:  # the same warmup + cosine as Quest 4.4
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    name = "baseline Blurb" if args.baseline else "RoPE Blurb"
    print(f"{name}: {model.count_parameters():,} parameters, {steps:,} steps on {device}")

    for step in range(steps):
        x, y = tb.sample_batch(train_stream, cfg["batch_size"], device)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        if step % 3000 == 0:
            print(f"  step {step:>6,}  train loss {loss.item():.3f}")

    print(f"Validation loss (200 fixed batches): {fixed_val_loss(model, val_stream, device):.4f}")


if __name__ == "__main__":
    main()
