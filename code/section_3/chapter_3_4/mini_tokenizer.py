# Quest 3.4: Build a mini tokenizer trainer
# Practice with vocabularies and encode/decode loops 🎮

import json
import re
from pathlib import Path


class MiniTokenizer:
    """A tiny educational tokenizer."""

    UNK_TOKEN = "<UNK>"

    def __init__(self) -> None:
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}

    def normalize(self, text: str) -> str:
        """Lowercase text and remove noisy punctuation."""
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def fit(self, texts: list[str]) -> None:
        """Build a vocabulary from training texts."""
        vocab = sorted({
            word
            for text in texts
            for word in self.normalize(text).split()
        })

        vocab = [self.UNK_TOKEN] + vocab
        self.token_to_id = {token: i for i, token in enumerate(vocab)}
        self.id_to_token = {i: token for token, i in self.token_to_id.items()}

    def encode(self, text: str) -> list[int]:
        """Convert text into token IDs."""
        words = self.normalize(text).split()
        unk_id = self.token_to_id[self.UNK_TOKEN]
        return [self.token_to_id.get(word, unk_id) for word in words]

    def decode(self, token_ids: list[int]) -> str:
        """Convert token IDs back to text."""
        return " ".join(self.id_to_token[token_id] for token_id in token_ids)

    def save(self, path: str) -> None:
        """Save the vocabulary to disk."""
        Path(path).write_text(json.dumps(self.token_to_id, indent=2), encoding="utf-8")


if __name__ == "__main__":
    training_texts = [
        "Battle monsters in a haunted forest",
        "Build a deck and explore cursed ruins",
        "A cozy deckbuilder about ghost cows",
    ]

    tokenizer = MiniTokenizer()
    tokenizer.fit(training_texts)

    print("Vocabulary:", list(tokenizer.token_to_id.keys()))

    test = "Battle ghost cows"
    ids = tokenizer.encode(test)
    print(f"\nEncode: '{test}' -> {ids}")

    back = tokenizer.decode(ids)
    print(f"Decode: {ids} -> '{back}'")

    tokenizer.save("vocab.json")
    print("\n✅ Vocabulary saved to vocab.json")
