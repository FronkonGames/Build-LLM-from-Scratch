# Quest 3.3: Compare three tokenizers
# Practice with text splitting strategies 🎮


def char_tokenize(text: str) -> list[str]:
    """Split text into characters."""
    return list(text)


def word_tokenize(text: str) -> list[str]:
    """Split text on whitespace."""
    return text.split()


def simple_subword_tokenize(text: str) -> list[str]:
    """
    A tiny handcrafted subword tokenizer.

    This is not a real BPE implementation yet.
    It just demonstrates the idea that useful word chunks
    can be reused across multiple words.
    """
    replacements = {
        "roguelike": ["rogue", "like"],
        "deckbuilder": ["deck", "builder"],
        "cyberpunk": ["cyber", "punk"],
        "storydriven": ["story", "driven"],
    }

    tokens: list[str] = []
    for word in text.lower().split():
        cleaned = word.strip(".,!?;:\"'()")
        tokens.extend(replacements.get(cleaned, [cleaned]))
    return tokens


def describe(name: str, tokens: list[str]) -> None:
    """Print a formatted summary for one strategy."""
    print(f"\n{name}")
    print("-" * len(name))
    print(tokens)
    print(f"Token count: {len(tokens)}")


if __name__ == "__main__":
    sample = "A storydriven roguelike deckbuilder set in a cyberpunk arcade."

    print("🎮 TOKENIZER COMPARISON")
    print("=" * 50)
    print(f"Sample text: {sample}")

    char_tokens = char_tokenize(sample)
    word_tokens = word_tokenize(sample)
    subword_tokens = simple_subword_tokenize(sample)

    describe("Character Tokenizer", char_tokens)
    describe("Word Tokenizer", word_tokens)
    describe("Simple Subword Tokenizer", subword_tokens)

    print("\n🧠 Conclusion")
    print("Subword tokenization keeps sequences shorter than characters")
    print("while staying more flexible than whole-word vocabularies.")
