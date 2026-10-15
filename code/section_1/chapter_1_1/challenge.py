"""Quest 1.1 Challenge Yourself.

Ask for a prefix, a core, and a suffix, then score the name.
"""

prefix = input("Prefix: ").strip()
core = input("Core: ").strip()
suffix = input("Suffix (or press Enter to skip): ").strip()

parts = [part for part in (prefix, core, suffix) if part]
game_name = " ".join(parts)

# Length likes names near 14 characters. Alliteration is a bonus.
length = len(game_name)
length_score = max(0, 100 - abs(14 - length) * 4)

same_letter = False
if prefix and core and prefix[0].lower() == core[0].lower():
    same_letter = True

catchiness = min(100, length_score + (15 if same_letter else 0))

print()
print(f"Your Game Name: {game_name}")
print(f"Catchiness Score: {catchiness} / 100")
print(f"Name length: {length} characters")
if same_letter:
    print(f"Alliteration: {prefix[0].upper()} and {core[0].upper()}")
