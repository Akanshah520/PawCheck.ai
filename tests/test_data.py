"""Checks on the loaded database. Run:  pytest"""
import os
from pathlib import Path

import psycopg
import pytest
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


@pytest.fixture
def cur():
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        with conn.cursor() as cursor:
            yield cursor
        conn.rollback()  # tests never leave anything behind


def verdicts(cur, name, species):
    cur.execute(
        """SELECT s.verdict FROM food_aliases a JOIN food_safety s USING (food_key)
           WHERE a.alias = %s AND s.species = %s""",
        (name, species),
    )
    return {row[0] for row in cur.fetchall()}


@pytest.mark.parametrize("species", ["dog", "cat"])
@pytest.mark.parametrize("name", ["pyaz", "lehsun", "kishmish", "imli", "chocolate", "xylitol", "chai"])
def test_known_dangers_are_never_allowed(cur, name, species):
    assert verdicts(cur, name, species) == {"avoid"}


def test_unsourced_food_is_unknown(cur):
    assert verdicts(cur, "dal", "dog") == {"unknown"}


def test_every_food_has_a_row_for_both_species(cur):
    cur.execute("SELECT food_key FROM food_safety GROUP BY 1 HAVING count(DISTINCT species) < 2")
    assert cur.fetchall() == []


@pytest.mark.parametrize("verdict, constraint", [
    ("safe", "verdict_needs_source"),
    ("avoid", "verdict_needs_source"),
])
def test_database_refuses_a_verdict_without_a_source(cur, verdict, constraint):
    with pytest.raises(psycopg.errors.CheckViolation) as error:
        cur.execute(
            """INSERT INTO food_safety (food_key, species, form, verdict, hazard_type, reason)
               VALUES ('okra', 'dog', 'cooked', %s, 'other', 'someone guessed')""",
            (verdict,),
        )
    assert error.value.diag.constraint_name == constraint
