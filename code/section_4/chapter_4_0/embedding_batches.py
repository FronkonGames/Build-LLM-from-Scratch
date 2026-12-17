# Quest 4.0: Turn token IDs into training batches
# Practice with embeddings and tensor shapes 🎮

import torch
import torch.nn as nn


if __name__ == "__main__":
    # Simulated token sequences: [batch_size, sequence_length]
    # Each number is a token ID. Think of it as a word's index in the vocabulary.
    # Two sequences of 4 tokens each (batch_size=2, sequence_length=4).
    token_ids = torch.tensor([
        [1, 4, 7, 2],
        [3, 5, 9, 6],
    ])

    vocab_size = 20       # How many unique tokens exist in our vocabulary
    embedding_dim = 8     # How many numbers describe each token's meaning

    # nn.Embedding is a lookup table: given a token ID, it returns a learned
    # vector of size embedding_dim.  Before training these vectors are random;
    # after training they capture semantic relationships between tokens.
    token_embedding = nn.Embedding(vocab_size, embedding_dim)

    # The forward pass: each integer token ID gets replaced by its vector
    embedded = token_embedding(token_ids)

    print("🧱 EMBEDDING BATCH DEMO")
    print("=" * 40)
    print("Token IDs shape:", token_ids.shape)   # [2, 4]
    print("Embedded shape:", embedded.shape)      # [2, 4, 8]

    # Shape explanation:
    #   token_ids  -> [batch, sequence_length]
    #   embedded   -> [batch, sequence_length, embedding_dim]
    #
    # The 2D grid of integers became a 3D block of floats because each single
    # integer was expanded into embedding_dim numbers.  This is how the model
    # turns discrete words into continuous vectors it can do math on.
    print("\nDimension meanings:")
    print("  token_ids -> [batch, sequence_length]")
    print("  embedded  -> [batch, sequence_length, embedding_dim]")
    print(f"\nEach token ID became a vector of {embedding_dim} learnable numbers.")
    print(f"Example: token ID {token_ids[0, 0].item()} maps to:")
    print(f"  {embedded[0, 0].detach()}")
