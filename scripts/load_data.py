"""Create the tables and load the CSV files into Postgres.

Run from the project folder:  python scripts/load_data.py
"""
import csv
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg import sql

ROOT = Path(__file__).resolve().parent.parent
# Parents first: food_safety points at foods and sources, so they must exist.
TABLES = ["sources", "foods", "food_aliases", "food_safety", "food_nutrition"]


def load_table(cur, table):
    with open(ROOT / "data" / f"{table}.csv", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        # An empty CSV cell means "no value", so store NULL and not "".
        rows = [[value or None for value in row.values()] for row in reader]
    if rows:
        query = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
            sql.Identifier(table),
            sql.SQL(", ").join(map(sql.Identifier, reader.fieldnames)),
            sql.SQL(", ").join(sql.Placeholder() * len(reader.fieldnames)),
        )
        cur.executemany(query, rows)
    print(f"{table:15} {len(rows):4} rows")


def main():
    load_dotenv(ROOT / ".env")
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL is missing. Copy .env.example to .env and fill it in.")
    # Everything below is one transaction: if any row is bad, nothing changes.
    with psycopg.connect(url) as conn, conn.cursor() as cur:
        cur.execute((ROOT / "db" / "schema.sql").read_text(encoding="utf-8"))
        for table in TABLES:
            load_table(cur, table)
    print("Done.")


if __name__ == "__main__":
    main()
