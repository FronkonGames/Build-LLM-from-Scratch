# Quest 4.2: Visualize attention
# Practice with attention scores and masking 🎮

import torch


def masked_self_attention(x: torch.Tensor) -> torch.Tensor:
    """Compute causal self-attention weights for a single sequence.

    In full multi-head attention, x would first be projected into separate
    Q (Query), K (Key), and V (Value) matrices via learned linear layers:
        Q = x @ W_q,  K = x @ W_k,  V = x @ W_v
    Here we skip projections and use x directly as Q, K, and V so you can
    focus on the core attention math.  See text.md for the complete version.

    Args:
        x: Token embeddings of shape [sequence_length, embed_dim].

    Returns:
        Attention weight matrix of shape [sequence_length, sequence_length].
        Entry [i, j] tells us how much token i attends to token j.
    """
    dim = x.size(-1)

    # Step 1: Compute raw attention scores.
    # Q @ K^T gives a score for every pair of tokens. "How relevant is
    # token j when predicting the next piece of information at position i?"
    scores = x @ x.T / (dim ** 0.5)
    # We divide by sqrt(dim) to keep the scores from growing too large
    # when embedding dimensions are big.  Large scores would push softmax
    # into regions where gradients nearly vanish, making learning hard.

    # Step 2: Apply the causal mask.
    # We set future positions to -inf so that after softmax they become 0.
    # This prevents token i from "seeing" tokens at positions i+1, i+2, ...
    # exactly the constraint a language model needs (predict the future
    # without peeking at it).
    mask = torch.triu(torch.ones_like(scores), diagonal=1).bool()
    scores = scores.masked_fill(mask, float("-inf"))

    # Step 3: Softmax turns raw scores into a probability distribution.
    # Each row now sums to 1.  The model "spends" its attention budget
    # across the tokens it is allowed to see.
    weights = torch.softmax(scores, dim=-1)

    return weights


if __name__ == "__main__":
    torch.manual_seed(42)

    # 4 tokens, each represented by a 4-dimensional embedding vector
    x = torch.randn(4, 4)
    weights = masked_self_attention(x)

    print("👀 ATTENTION WEIGHTS (causal mask applied)")
    print("=" * 40)
    print(weights)
    print()
    print("Reading the matrix:")
    print("  Row i = how token i distributes attention over tokens 0..i")
    print("  Row 0 can only look at itself (100% on position 0)")
    print("  Row 3 can look at all four tokens (positions 0-3)")
    print()
    print("Each row sums to 1:")
    print(f"  {weights.sum(dim=-1)}")
