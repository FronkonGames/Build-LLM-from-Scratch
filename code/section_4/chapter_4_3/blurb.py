# Quest 4.3: Assemble Blurb
# Build a complete GPT-2-style language model 🎮
#
# Blurb = token + position embeddings
#       -> N transformer blocks (attention + feed-forward, each with a residual)
#       -> final LayerNorm
#       -> linear head to vocabulary logits (weight-tied with the token embeddings)
#
# Extras that real models use too:
#   - explicit Q/K/V projections, so we can keep a KV cache for fast generation
#   - zero-init of each block's last layers, so every block starts as "do nothing"
#   - small (std 0.02) starting embeddings, so the first loss is about ln(vocab_size)
#   - optional dropout (off by default)

import torch
import torch.nn as nn
import torch.nn.functional as F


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


if __name__ == "__main__":
    import math

    torch.manual_seed(42)

    vocab_size = 500
    model = Blurb(vocab_size=vocab_size, embed_dim=64, num_heads=4, num_layers=4, block_size=128)

    print("🏗️ Blurb MODEL")
    print("=" * 40)
    print(f"Parameters: {model.count_parameters():,}")
    print()

    # A batch of 2 sequences, 16 tokens each
    sample_input = torch.randint(0, vocab_size, (2, 16))
    logits, _ = model(sample_input)                # ignore the KV cache during a full pass
    print(f"Input shape:  {sample_input.shape}")   # [2, 16]
    print(f"Output shape: {logits.shape}")         # [2, 16, 500]

    # Health check: an untrained model should be about as unsure as a blind guess
    targets = torch.randint(0, vocab_size, (2, 16))
    loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))
    print(f"Loss before training: {loss.item():.2f} (blind guess: {math.log(vocab_size):.2f})")
    print()

    # KV cache demo: process a 5-token prompt once, then feed ONE new token
    prompt = torch.randint(0, vocab_size, (1, 5))
    logits, kv = model(prompt)                       # full pass, keep the cache
    next_token = logits[:, -1:, :].argmax(dim=-1)    # greedy pick of the next token
    logits, kv = model(next_token, past_kv=kv)       # one token in, cache grows by one
    print(f"KV cache demo: 5 prompt tokens + 1 new token = {kv[0][0].shape[2]} cached positions per layer")
    print()

    print("📊 Per-layer parameter counts:")
    for name, param in model.named_parameters():
        print(f"  {name:40} {param.numel():>8,}")
