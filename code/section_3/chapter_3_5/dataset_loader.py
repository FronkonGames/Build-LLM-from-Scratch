# Quest 3.5: Build a batch-ready dataset loader
# Practice with train/validation splits and context windows 🎮


def train_val_split(items: list[int], train_ratio: float = 0.9) -> tuple[list[int], list[int]]:
    """Split a token stream into train and validation segments."""
    split_index = int(len(items) * train_ratio)
    return items[:split_index], items[split_index:]


def make_training_pairs(token_ids: list[int], context_size: int) -> list[tuple[list[int], list[int]]]:
    """Create input-target pairs for next-token prediction."""
    pairs: list[tuple[list[int], list[int]]] = []

    for i in range(len(token_ids) - context_size):
        x = token_ids[i:i + context_size]
        y = token_ids[i + 1:i + context_size + 1]
        pairs.append((x, y))

    return pairs


def make_batches(
    pairs: list[tuple[list[int], list[int]]],
    batch_size: int,
) -> list[tuple[list[list[int]], list[list[int]]]]:
    """Group training pairs into batches."""
    batches = []

    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        x_batch = [x for x, _ in chunk]
        y_batch = [y for _, y in chunk]
        batches.append((x_batch, y_batch))

    return batches


if __name__ == "__main__":
    # Example token stream from a pretend tokenizer
    token_stream = [
        10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
        20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
        30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
    ]

    context_size = 4
    batch_size = 3

    train_tokens, val_tokens = train_val_split(token_stream, train_ratio=0.8)

    train_pairs = make_training_pairs(train_tokens, context_size=context_size)
    val_pairs = make_training_pairs(val_tokens, context_size=context_size)

    train_batches = make_batches(train_pairs, batch_size=batch_size)
    val_batches = make_batches(val_pairs, batch_size=batch_size)

    print("📦 DATASET LOADER DEMO")
    print("=" * 40)
    print("Train tokens:", train_tokens)
    print("Validation tokens:", val_tokens)
    print("Train pairs:", len(train_pairs))
    print("Validation pairs:", len(val_pairs))
    print("Train batches:", len(train_batches))
    print("Validation batches:", len(val_batches))

    first_x, first_y = train_batches[0]
    print("\nFirst batch inputs:", first_x)
    print("First batch targets:", first_y)
