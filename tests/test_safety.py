"""Tests for the dish checker. Run:  python -m pytest"""
import os
from pathlib import Path

import psycopg
import pytest
from dotenv import load_dotenv

from pawcheck.__main__ import parse_ingredients
from pawcheck.safety import Rule, check_dish, judge, strictest

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


# --- The rules on their own. No database, so these are instant. ---

@pytest.mark.parametrize("verdicts, expected", [
    (["safe", "safe"], "safe"),
    (["safe", "limited"], "limited"),
    (["limited", "unknown"], "unknown"),
    (["unknown", "avoid", "safe"], "avoid"),
    ([], "unknown"),
])
def test_strictest_verdict_wins(verdicts, expected):
    assert strictest(verdicts) == expected


def test_a_food_with_no_rows_is_unknown():
    assert judge("dragon fruit", None, []).verdict == "unknown"


def test_missing_form_asks_a_question_instead_of_guessing():
    rules = [Rule("Chicken", "cooked", "safe"), Rule("Chicken", "raw", "avoid", "infection")]
    result = judge("chicken", None, rules)
    assert result.verdict == "unknown"
    assert "cooked, raw" in result.question


def test_one_known_form_does_not_answer_for_another():
    assert judge("pasta", "fried", [Rule("Pasta", "cooked", "safe")]).verdict == "unknown"


def test_plain_food_rule_does_not_cover_frying():
    assert judge("carrot", "fried", [Rule("Carrot", "any", "safe")]).verdict == "unknown"


def test_poison_stays_poison_in_every_form():
    onion = [Rule("Onion", "any", "avoid", "poison")]
    assert judge("onion", "fried", onion).verdict == "avoid"


def test_parse_ingredients():
    assert parse_ingredients("chicken: Cooked, onion, ") == [("chicken", "cooked"), ("onion", None)]


# --- The checker with the real database. ---

@pytest.fixture(scope="module")
def conn():
    # One connection for the whole file: opening one per test is slow on Neon.
    with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
        yield connection


@pytest.mark.parametrize("dish, species, ingredients, expected", [
    ("plain chicken and rice", "dog", "chicken:cooked, rice:cooked", "safe"),
    ("plain chicken and rice", "cat", "chicken:cooked, rice:cooked", "limited"),
    ("chicken curry", "cat", "chicken:cooked, pyaz, lehsun, haldi:powdered", "avoid"),
    ("aloo gobi, no onion", "dog", "aloo:cooked, gobi:cooked", "safe"),
    ("aloo gobi with jeera", "dog", "aloo:cooked, gobi:cooked, jeera", "unknown"),
    ("dal chawal", "dog", "dal:cooked, chawal:cooked", "unknown"),
    ("sambar", "dog", "toor dal:cooked, imli", "avoid"),
    ("kheer", "dog", "chawal:cooked, doodh, kishmish", "avoid"),
    ("french fries", "dog", "aloo:fried", "avoid"),
    ("something new", "dog", "chicken:cooked, dragon fruit", "unknown"),
    ("nothing at all", "dog", "", "unknown"),
])
def test_dishes(conn, dish, species, ingredients, expected):
    assert check_dish(conn, species, parse_ingredients(ingredients)).verdict == expected


def test_messy_typing_still_finds_the_food(conn):
    assert check_dish(conn, "dog", [("  Hari   MIRCH ", None)]).verdict == "avoid"


def test_poison_flag_is_only_for_poison(conn):
    assert check_dish(conn, "cat", [("onion", None)]).is_poison
    assert not check_dish(conn, "dog", [("bones", None)]).is_poison


def test_every_firm_answer_has_a_source(conn):
    result = check_dish(conn, "cat", parse_ingredients("chicken:cooked, pyaz, dal"))
    for item in result.ingredients:
        assert item.verdict == "unknown" or item.rule.source_url


@pytest.mark.parametrize("species, form", [("hamster", None), ("dog", "microwaved")])
def test_bad_input_is_refused(conn, species, form):
    with pytest.raises(ValueError):
        check_dish(conn, species, [("carrot", form)])


def test_ripe_fruit_is_raw_fruit_unless_ripeness_matters():
    raw = Rule("Mango", "raw", "limited")
    assert judge("mango", "ripe", [raw]).verdict == "limited"
    assert judge("mango", "unripe", [raw]).verdict == "unknown"
    assert judge("x", "ripe", [raw, Rule("X", "unripe", "avoid")]).verdict == "unknown"
