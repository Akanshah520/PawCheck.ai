"""Tests for the guidance search. Run:  python -m pytest

Load the guidance first:  python -m scripts.load_guidance
"""
import os
from pathlib import Path

import psycopg
import pytest
from dotenv import load_dotenv

from pawcheck.knowledge import search, translate_names

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


@pytest.fixture(scope="module")
def conn():
    with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
        yield connection


def test_hindi_names_become_english(conn):
    assert translate_names(conn, "Is Pyaz bad? What about hari mirch?") == \
        "is onion bad? what about green chilli?"


def test_finds_the_right_passage(conn):
    assert search(conn, "why are kishmish dangerous for dogs", "dog")[0].key == "grape-why"


def test_never_returns_advice_for_the_other_species(conn):
    keys = [p.key for p in search(conn, "why are grapes dangerous", "cat", limit=28)]
    assert "grape-cat" in keys
    assert "grape-why" not in keys  # that passage is about dogs


def test_off_topic_question_finds_nothing(conn):
    assert search(conn, "who won the cricket world cup", "dog") == []


def test_every_passage_has_a_source(conn):
    assert conn.execute("SELECT count(*) FROM guidance WHERE url NOT LIKE 'https://%'").fetchone()[0] == 0
