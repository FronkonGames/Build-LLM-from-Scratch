"""Quest 1.2 Challenge Yourself.

Score a list of names, label each one, and flag the ones that are
both original and memorable.
"""

names = [
    "Stardew Valley",
    "Dark Souls III",
    "Celeste",
    "Hollow Knight",
    "Portal 2",
    "AB",
    "The Extremely Long Legendary Chronicle of Everything",
]


def score_name(name: str) -> int:
    """1 to 10. Short and alliterative scores higher. Digits score lower."""
    length = len(name)
    words = name.split()
    alliteration = (
        len(words) > 1 and words[0][0].lower() == words[-1][0].lower()
    )
    has_digit = any(char.isdigit() for char in name)

    score = 5
    if 8 <= length <= 20:
        score += 3
    elif length < 5 or length > 30:
        score -= 3
    if alliteration:
        score += 2
    if has_digit:
        score -= 2
    return max(1, min(10, score))


def label(score: int) -> str:
    if score <= 4:
        return "weak"
    if score <= 7:
        return "decent"
    return "catchy"


for name in names:
    score = score_name(name)
    kind = label(score)
    print(f"{name}: {score}/10 ({kind})")

    has_digit = any(char.isdigit() for char in name)
    is_sequel = any(token in name for token in ("II", "III", "IV"))
    is_original = not has_digit and not is_sequel
    is_memorable = len(name) <= 20 and score >= 7

    if is_original:
        if is_memorable:
            print("  Flag: original and memorable")
