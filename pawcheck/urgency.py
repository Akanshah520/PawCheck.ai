"""Explain, with a source, why calling a vet can't wait."""
import csv
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "data" / "why_call_now.csv"
with open(PATH, encoding="utf-8", newline="") as file:
    REASONS = {(row["food"], row["species"]): row for row in csv.DictReader(file)}


def why_call_now(results, unwell):
    """Return one line. A reason about the food they ate beats a general one."""
    eaten = [(item.rule.food.lower(), pet)
             for result in results for item in result.ingredients if item.is_poison
             for pet in (result.species, "both")]
    general = ("unwell" if unwell else "any", "both")
    row = next(REASONS[key] for key in [*eaten, general] if key in REASONS)
    return f"Why it can't wait: {row['text']} ({row['publisher']}, {row['url']})"
