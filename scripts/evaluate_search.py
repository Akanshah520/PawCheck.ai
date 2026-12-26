"""Measure how well the guidance search works.

Run from the project folder:  python -m scripts.evaluate_search
"""
import csv
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

from pawcheck.knowledge import MAX_GAP, MIN_SIMILARITY, search

ROOT = Path(__file__).resolve().parent.parent


def main():
    load_dotenv(ROOT / ".env")
    with open(ROOT / "data" / "guidance_questions.csv", encoding="utf-8", newline="") as f:
        questions = list(csv.DictReader(f))

    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        for split in ("tune", "test"):
            first = top3 = shown = answerable = refused = off_topic = 0
            for q in (q for q in questions if q["split"] == split):
                keys = [p.key for p in search(conn, q["question"], q["species"])]
                if q["expected_key"]:
                    answerable += 1
                    shown += len(keys)
                    first += keys[:1] == [q["expected_key"]]
                    top3 += q["expected_key"] in keys
                    if q["expected_key"] not in keys:
                        print(f"  missed: {q['question']!r} found {keys}")
                else:
                    off_topic += 1
                    refused += not keys
                    if keys:
                        print(f"  should have found nothing: {q['question']!r} found {keys}")
            print(f"{split}: right passage first {first}/{answerable}, in top 3 {top3}/{answerable}, "
                  f"passages shown per answer {shown / answerable:.1f}, "
                  f"off-topic refused {refused}/{off_topic}")
    print(f"(similarity cut-off {MIN_SIMILARITY}, gap {MAX_GAP})")


if __name__ == "__main__":
    main()
