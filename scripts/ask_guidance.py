"""Ask the vet notes a question from the terminal.

    python -m scripts.ask_guidance cat "how soon would my cat get sick from lehsun?"
"""
import argparse
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

from pawcheck.knowledge import search, translate_names

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(prog="python -m scripts.ask_guidance")
    parser.add_argument("species", choices=["cat", "dog"])
    parser.add_argument("question")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        print(f"\nSearching for: {translate_names(conn, args.question)}\n")
        passages = search(conn, args.question, args.species)

    if not passages:
        print("No vet note is close enough to answer this.")
    for passage in passages:
        print(f"[{passage.similarity:.2f}] {passage.text}")
        print(f"       {passage.publisher}: {passage.url}\n")


if __name__ == "__main__":
    main()
