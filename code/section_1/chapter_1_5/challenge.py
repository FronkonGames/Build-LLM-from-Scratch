"""Quest 1.5 Challenge Yourself.

Generate 10 names, rate one, and save the list to a file.
"""

import json
from pathlib import Path

from game_generator_oop import GameNameGenerator


class SavingGenerator(GameNameGenerator):
    """The quest generator, plus save and load."""

    def rate_name_text(self, name: str, rating: int) -> bool:
        """Rate a generated name by its text, from 1 to 5."""
        if not 1 <= rating <= 5:
            print("Rating must be between 1 and 5.")
            return False
        for entry in self.history:
            if entry["full_name"] == name:
                entry["rating"] = rating
                return True
        return False

    def save_to_file(self, filename: str) -> None:
        path = Path(filename)
        path.write_text(json.dumps(self.history, indent=2), encoding="utf-8")
        print(f"Saved {len(self.history)} names to {path}")

    def load_from_file(self, filename: str) -> None:
        path = Path(filename)
        self.history = json.loads(path.read_text(encoding="utf-8"))
        print(f"Loaded {len(self.history)} names from {path}")


if __name__ == "__main__":
    generator = SavingGenerator(author="Player One")
    for _ in range(10):
        entry = generator.generate()
        print(entry["full_name"])

    first = generator.history[0]["full_name"]
    generator.rate_name_text(first, 5)

    out = Path(__file__).with_name("generated_names.json")
    generator.save_to_file(out)

    check = SavingGenerator(author="Player One")
    check.load_from_file(out)
    print("First loaded name:", check.get_history()[-1]["full_name"])
