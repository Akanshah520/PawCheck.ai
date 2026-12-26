"""Embed the vet guidance and load it into Postgres.

Run from the project folder, after load_data.py:  python -m scripts.load_guidance
"""
import csv
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

from pawcheck.knowledge import embed

ROOT = Path(__file__).resolve().parent.parent


def main():
    load_dotenv(ROOT / ".env")
    with open(ROOT / "data" / "guidance.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    vectors = embed([row["text"] for row in rows])

    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        conn.execute((ROOT / "db" / "guidance.sql").read_text(encoding="utf-8"))
        register_vector(conn)  # only possible once the vector extension exists
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO guidance VALUES (%s, %s, %s, %s, %s, %s)",
                [(*row.values(), vector) for row, vector in zip(rows, vectors)],
            )
    print(f"guidance {len(rows)} passages loaded")


if __name__ == "__main__":
    main()
