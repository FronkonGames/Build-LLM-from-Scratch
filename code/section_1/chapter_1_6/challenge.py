"""Quest 1.6 Challenge Yourself.

A JSON name list with add, remove, search, a backup before each
change, and a CSV export.
"""

import csv
import json
import shutil
from pathlib import Path


class GameNameDatabase:
    def __init__(self, db_path="names.json"):
        self.db_path = Path(db_path)
        self.names = self._load()

    def _load(self) -> list[dict]:
        if not self.db_path.exists():
            return []
        try:
            data = json.loads(self.db_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            print(f"Could not read {self.db_path}: {error}")
            return []
        if not isinstance(data, list):
            print("Database file is not a list. Starting empty.")
            return []
        return data

    def _backup(self) -> None:
        if not self.db_path.exists():
            return
        backup = self.db_path.with_suffix(self.db_path.suffix + ".bak")
        try:
            shutil.copy2(self.db_path, backup)
        except OSError as error:
            print(f"Backup failed: {error}")

    def _save(self) -> bool:
        self._backup()
        try:
            self.db_path.write_text(
                json.dumps(self.names, indent=2),
                encoding="utf-8",
            )
        except OSError as error:
            print(f"Save failed: {error}")
            return False
        return True

    def add_name(self, name: dict) -> bool:
        """Add a new game name."""
        if "full_name" not in name:
            print("A name needs a full_name.")
            return False
        new_id = max((item.get("id", 0) for item in self.names), default=0) + 1
        entry = {"id": new_id, "full_name": name["full_name"]}
        self.names.append(entry)
        return self._save()

    def remove_name(self, name_id: int) -> bool:
        """Remove a name by ID."""
        kept = [item for item in self.names if item.get("id") != name_id]
        if len(kept) == len(self.names):
            return False
        self.names = kept
        return self._save()

    def search(self, keyword: str) -> list[dict]:
        """Search names by keyword."""
        needle = keyword.lower()
        return [
            item for item in self.names
            if needle in item.get("full_name", "").lower()
        ]

    def export_csv(self, filename: str) -> bool:
        """Export all names to CSV."""
        try:
            with open(filename, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["id", "full_name"])
                writer.writeheader()
                writer.writerows(self.names)
        except OSError as error:
            print(f"Export failed: {error}")
            return False
        return True

    def get_stats(self) -> dict:
        """Return statistics about the database."""
        return {"total_names": len(self.names)}


if __name__ == "__main__":
    folder = Path(__file__).parent
    database = GameNameDatabase(folder / "challenge_names.json")
    database.add_name({"full_name": "Quiet Pond"})
    database.add_name({"full_name": "Raid Zone 2"})
    print("Search 'raid':", database.search("raid"))
    print("Removed:", database.remove_name(1))
    csv_path = folder / "challenge_names.csv"
    print("Exported:", database.export_csv(csv_path))
    print(database.get_stats())
