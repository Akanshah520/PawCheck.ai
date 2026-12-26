"""Tests for the whole chat. The AI is scripted, so they are free and repeatable."""
import os
from itertools import count
from pathlib import Path

import psycopg
import pytest
from dotenv import load_dotenv

from pawcheck.orchestrator import PawCheck, about_pet
from pawcheck.understand import (
    Facts, clean_no, foods_ruled_out, plain_yes, says_eaten, species_in,
    understand_with_keywords,
)

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
URL = os.environ.get("DATABASE_URL")
needs_database = pytest.mark.skipif(not URL, reason="DATABASE_URL is not set")
chat_ids = count()


def facts(**changes):
    """An empty form, with only the given fields filled in."""
    form = dict(intent="food_check", species=None, dish=None, ingredients=[], absent=[],
                likely_ingredients=[], new_topic=False, already_eaten=False, unwell=False)
    return Facts(**(form | changes))


def food(name, form=None):
    return {"name": name, "form": form}


@pytest.fixture(scope="module")
def app():
    app = PawCheck(lambda: psycopg.connect(URL), search=lambda *args, **kwargs: [])
    app.keywords = lambda message, names, summary, history, asked: (
        understand_with_keywords(message, names, asked), False)
    return app


def chat(app, *turns):
    """Each turn is a message (keywords read it) or a (message, AI facts) pair."""
    chat_id = f"test-{next(chat_ids)}"
    states = []
    for turn in turns:
        if isinstance(turn, str):
            message, app.understand = turn, app.keywords
        else:
            message, form = turn
            app.understand = lambda *args, form=form: (form, True)
        states.append(app.ask(message, chat_id))
    return states


# --- Small pieces. No database needed. ---

@pytest.mark.parametrize("text, pets", [
    ("can my puppy eat this", ["dog"]), ("meri billi ko", ["cat"]),
    ("is a hot dog ok for my cat", ["cat"]), ("cat and dog", ["dog", "cat"]), ("is it ok", []),
])
def test_species_in(text, pets):
    assert species_in(text) == pets


@pytest.mark.parametrize("text, expected", [
    ("my dog ate a grape", True), ("she hasn't eaten it yet", False),
    ("he ate onion but has not eaten garlic", True), ("can he eat rice", False),
    ("my dog had kheer", True), ("the curry, it had onion", False),
])
def test_says_eaten(text, expected):
    assert says_eaten(text) is expected


@pytest.mark.parametrize("text, expected", [
    ("no", True), ("none of those", True), ("not sure", False),
    ("I don't know", False), ("yes", False),
])
def test_only_a_clear_no_counts(text, expected):
    assert clean_no(text) is expected


@pytest.mark.parametrize("text, expected", [
    ("Yes!", True), ("all of them", True), ("yes it has a few of them", False),
    ("yes, onion", False), ("no", False),
])
def test_only_a_bare_yes_covers_everything(text, expected):
    assert plain_yes(text) is expected


def test_why_is_about_the_right_pet():
    text = "Cats are most sensitive. Dogs get ill too. Garlic is worse."
    assert about_pet(text, "dog") == "Dogs get ill too. Garlic is worse."
    assert about_pet(text, "cat") == "Cats are most sensitive. Garlic is worse."


@needs_database
@pytest.mark.parametrize("text, expected", [
    ("no onion", {"onion"}), ("without pyaz or garlic", {"onion", "garlic"}),
    ("no onion but it has garlic", {"onion"}), ("garlic hai, pyaz nahi hai", {"onion"}),
    ("why can't dogs eat onion", set()), ("I'm not sure about the onion", set()),
    ("not only onion", set()),
])
def test_foods_ruled_out(app, text, expected):
    assert foods_ruled_out(text, app.names) == expected


# --- Whole chats ---

@needs_database
def test_a_hidden_ingredient_is_asked_about(app):
    first, second = chat(
        app,
        ("Can my dog have biryani?", facts(species="dog", dish="biryani", new_topic=True,
                                           likely_ingredients=["onion", "garlic"])),
        ("yes it has onion", facts(ingredients=[food("onion")])),
    )
    assert "onion" in first["reply"] and first["verdict"] is None
    assert second["verdict"] == "avoid"


@needs_database
def test_not_sure_twice_ends_in_unknown(app):
    form = facts(species="dog", dish="biryani", ingredients=[food("rice", "cooked")],
                 likely_ingredients=["onion"])
    states = chat(app, ("dog, biryani with rice", form), ("not sure", facts(absent=["onion"])),
                  ("I don't know", facts(absent=["onion"])))
    assert [s["verdict"] for s in states] == [None, None, "unknown"]
    assert "onion" in states[-1]["reply"]


@needs_database
def test_a_clear_no_lets_a_safe_dish_through(app):
    form = facts(species="dog", dish="chicken rice", likely_ingredients=["onion"],
                 ingredients=[food("chicken", "cooked"), food("rice", "cooked")])
    states = chat(app, ("dog, chicken rice", form), ("no", facts(absent=["onion"])))
    assert states[-1]["verdict"] in ("safe", "limited")


@needs_database
def test_the_ai_cannot_remove_a_worry(app):
    # The AI claims there is no onion and that this is off topic. The message says otherwise.
    state, = chat(app, ("can my cat have rice with onion",
                        facts(intent="off_topic", species="dog", absent=["onion"])))
    assert state["verdict"] == "avoid"
    assert state["notes"]["species"] == "cat"


@needs_database
def test_the_ai_cannot_swap_the_pet(app):
    states = chat(app, ("cat, banana", facts(species="cat", ingredients=[food("banana")])),
                  ("and grapes?", facts(species="dog", ingredients=[food("grapes")])))
    assert states[-1]["notes"]["species"] == "cat"


@needs_database
def test_a_new_dish_forgets_old_ingredients_but_keeps_the_pet(app):
    states = chat(
        app,
        ("Can my dog have onion?", facts(species="dog", ingredients=[food("onion")])),
        ("What about banana?", facts(ingredients=[food("banana")], new_topic=True)),
    )
    assert states[0]["verdict"] == "avoid"
    assert "onion" not in states[1]["notes"]["ingredients"]
    assert states[1]["notes"]["species"] == "dog"


@needs_database
def test_a_new_dish_hides_the_old_chat_from_the_ai(app):
    states = chat(
        app,
        ("Can my dog have cashews?", facts(species="dog", ingredients=[food("cashews")])),
        ("What about paratha?", facts(dish="paratha", new_topic=True)),
        ("yes", facts(ingredients=[food("onion")])),
    )
    assert "cashews" not in str(states[-1]["history"])
    assert "paratha" in str(states[-1]["history"])


@needs_database
def test_serving_advice_is_shown(app):
    state, = chat(app, "Can my dog have peanut butter?")
    assert "CHECK THE LABEL" in state["reply"]


@needs_database
def test_american_spelling_of_chilli(app):
    state, = chat(app, "Can my dog have chili powder?")
    assert state["verdict"] == "avoid"


@needs_database
def test_the_ai_cannot_pick_what_yes_covers(app):
    form = facts(species="cat", dish="paratha", likely_ingredients=["onion", "raisins"])
    states = chat(app, ("cat, paratha", form), ("yes", facts(ingredients=[food("onion")])))
    assert {"onion", "raisins"} <= set(states[-1]["notes"]["ingredients"])


@needs_database
def test_the_second_question_asks_which_ones(app):
    form = facts(species="dog", dish="poha", likely_ingredients=["onion", "garlic"])
    states = chat(app, ("dog, poha", form), ("yes, a few of them", facts()))
    assert "Which of these are in the poha" in states[-1]["reply"]


@needs_database
def test_an_added_ingredient_stays_in_the_same_dish(app):
    states = chat(
        app,
        ("Can my dog have onion?", facts(species="dog", ingredients=[food("onion")])),
        ("actually it has banana too", facts(ingredients=[food("banana")], new_topic=True)),
    )
    assert states[-1]["verdict"] == "avoid"


@needs_database
def test_changing_the_pet_checks_again(app):
    states = chat(app, ("dog, onion", facts(species="dog", ingredients=[food("onion")])),
                  ("what about my cat?", facts(species="cat")))
    assert states[-1]["notes"]["species"] == "cat"
    assert states[-1]["verdict"] == "avoid"


@needs_database
@pytest.mark.parametrize("message", [
    "my dog ate grapes", "my cat is vomiting", "help she swallowed onion",
])
def test_an_emergency_comes_before_any_question(app, message):
    # The AI misses it every time. The keywords must not.
    state, = chat(app, (message, facts(intent="off_topic")))
    assert "CALL A VET NOW" in state["reply"]
    assert "?" not in state["reply"].split("\n")[0]


@needs_database
def test_chats_do_not_share_memory(app):
    chat(app, ("dog, onion", facts(species="dog", ingredients=[food("onion")])))
    state, = chat(app, ("banana", facts(ingredients=[food("banana")])))
    assert state["notes"]["species"] is None
    assert "onion" not in state["notes"]["ingredients"]


@needs_database
@pytest.mark.parametrize("message", ["who won the cricket match?", "write me a poem"])
def test_off_topic_is_refused(app, message):
    state, = chat(app, message)
    assert "only help with" in state["reply"]


@needs_database
def test_other_animals_are_refused(app):
    state, = chat(app, "can my rabbit eat banana")
    assert "only know about cats and dogs" in state["reply"]


# --- Plan B: the same chats without any AI ---

@needs_database
def test_keywords_can_finish_a_chat(app):
    states = chat(app, "Can my dog have biryani?", "yes")
    assert "onion" in states[0]["reply"]
    assert states[-1]["verdict"] == "avoid"


@needs_database
def test_keywords_treat_unknown_words_as_unknown(app):
    states = chat(app, "Can my dog have zorgpie?", "no", "chicken cooked and glimfruit")
    assert states[-1]["verdict"] == "unknown"


@needs_database
def test_keywords_use_a_short_reply_about_form(app):
    states = chat(app, "Can my dog have chicken and rice?", "cooked")
    assert states[-1]["verdict"] in ("safe", "limited")


@needs_database
def test_no_key_falls_back_to_keywords(app, monkeypatch):
    from pawcheck.understand import understand
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    result, used_ai = understand("can my dog eat onion", app.names)
    assert not used_ai
    assert result.ingredients[0].name == "onion"
