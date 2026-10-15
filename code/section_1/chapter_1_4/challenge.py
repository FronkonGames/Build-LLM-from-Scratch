"""Quest 1.4 Challenge Yourself.

One short fight that uses every utility from the quest.
"""

from clean_utilities import calculate_damage, find_item, format_stats, roll_dice


inventory = [
    {"name": "Sword", "damage": 10, "value": 100},
    {"name": "Shield", "defense": 5, "value": 75},
    {"name": "Potion", "healing": 25, "value": 15},
]

print(format_stats(health=100, mana=50, strength=15))
print()

weapon = find_item(inventory, "sword")
potion = find_item(inventory, "potion")
print(f"Weapon: {weapon['name']} (+{weapon['damage']})")
print(f"Potion: {potion['name']} (heals {potion['healing']})")
print()

rolls = roll_dice(sides=20, count=1)
hit = rolls[0]
critical = hit == 20
print(f"Attack roll: {hit}")
damage = calculate_damage(weapon["damage"], multiplier=1.5, is_critical=critical)
print(f"Damage dealt: {damage}")
