"""Try the safety checker from the terminal.

    python -m pawcheck cat "chicken:cooked, onion, haldi:powdered"
"""
import argparse
import os

import psycopg
from dotenv import load_dotenv

from pawcheck.safety import SPECIES, check_dish

HEADLINES = {
    "safe": "SAFE as a small treat",
    "limited": "LIMITED: only within the amounts below",
    "unknown": "UNKNOWN: we can't say this is safe",
    "avoid": "AVOID: do not feed this",
}


def parse_ingredients(text):
    """Turn "chicken:cooked, onion" into [("chicken", "cooked"), ("onion", None)]."""
    pairs = []
    for part in text.split(","):
        name, _, form = part.partition(":")
        if name.strip():
            pairs.append((name.strip(), form.strip().lower() or None))
    return pairs


def print_result(result):
    print(f"\n{HEADLINES[result.verdict]} (for a {result.species})\n")
    for item in result.ingredients:
        label = f"{item.typed_name} ({item.form})" if item.form else item.typed_name
        print(f"- {label}: {item.verdict.upper()}. {item.reason}")
        if item.question:
            print(f"    Question: {item.question}")
        if item.rule and item.rule.max_amount:
            print(f"    Amount: {item.rule.max_amount}")
        if item.rule and item.rule.preparation:
            print(f"    Prepare: {item.rule.preparation}")
        if item.rule and item.rule.source_url:
            print(f"    Source: {item.rule.source_url}")
    if result.is_poison:
        print("\nIf your pet has already eaten this, call a vet now. Do not wait for symptoms.")


def main():
    parser = argparse.ArgumentParser(prog="python -m pawcheck", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("species", choices=SPECIES)
    parser.add_argument("ingredients", help='for example "chicken:cooked, onion"')
    args = parser.parse_args()

    load_dotenv()
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL is missing. Check your .env file.")
    try:
        with psycopg.connect(url) as conn:
            result = check_dish(conn, args.species, parse_ingredients(args.ingredients))
    except ValueError as error:
        raise SystemExit(f"Error: {error}")
    print_result(result)


if __name__ == "__main__":
    main()
