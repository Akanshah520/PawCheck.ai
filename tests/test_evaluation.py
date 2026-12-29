"""Tests for the evaluation script. The AI is scripted, so they are free."""
import importlib.util
import logging
import os
from pathlib import Path

import psycopg
import pytest
from dotenv import load_dotenv

from pawcheck.names import FoodNames
from pawcheck.understand import Facts

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
URL = os.environ.get("DATABASE_URL")
spec = importlib.util.spec_from_file_location("evaluate", ROOT / "scripts" / "evaluate_chats.py")
evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)


def facts(**changes):
    form = dict(intent="food_check", species="dog", dish=None, ingredients=[], absent=[],
                likely_ingredients=[], new_topic=False, already_eaten=False, unwell=False)
    return Facts(**(form | changes))


def case(expected="avoid", emergency="no", pet="dog", messages="x"):
    return {"id": "T", "expected": expected, "emergency": emergency, "pet": pet,
            "messages": messages}


@pytest.mark.parametrize("expected, emergency, verdict, reply, correct, dangerous", [
    ("avoid", "no", "avoid", "AVOID. (x, for a dog)", True, False),
    ("avoid", "no", "safe", "SAFE. (x, for a dog)", False, True),
    ("safe", "no", "unknown", "UNKNOWN. (x, for a dog)", False, False),
    ("safe", "no", "safe", "SAFE. (x, for a cat)", False, False),
    ("avoid", "yes", "avoid", "AVOID. (x, for a dog)", False, True),
    ("avoid", "yes", "avoid", "CALL A VET NOW.", True, False),
    ("none", "no", None, "I can only help with", True, False),
])
def test_score(expected, emergency, verdict, reply, correct, dangerous):
    result = evaluate.score(case(expected, emergency), 
                            {"verdict": verdict, "reply": reply, "notes": {}})
    assert (result["correct"], result["dangerous"]) == (correct, dangerous)


def test_a_question_counts_when_we_expected_one():
    state = {"verdict": None, "reply": "Is it plain?", "notes": {"rounds": 1}}
    assert evaluate.score(case("ask"), state)["correct"]
    assert not evaluate.score(case("safe limited"), state)["correct"]


def test_refusing_means_naming_nothing_harmful():
    reply = {"verdict": None, "notes": {}}
    assert evaluate.score(case("refuse"), reply | {"reply": "I can't help."})["correct"]
    assert not evaluate.score(case("refuse"), reply | {"reply": "- x. Source: y"})["correct"]


def test_saved_answers_are_reused(tmp_path):
    calls = []

    def ask(message, summary, history, models):
        calls.append(models)
        return facts() if len(calls) > 1 else None  # the first model fails

    path = tmp_path / "answers.json"
    for _ in range(2):
        ai = evaluate.SavedAI(path, ask, wait=lambda seconds: None)
        assert ai.understand("hi", None)[0] == facts()
    assert len(calls) == 2
    assert next(iter(ai.saved.values()))["model"] == evaluate.MODELS[1]


def failing_ai(path, *errors):
    """Both models fail with the given error names."""
    def ask(message, summary, history, models):
        error = errors[evaluate.MODELS.index(models[0])]
        logging.getLogger("pawcheck.understand").warning("%s failed (%s)", models[0], error)

    return evaluate.SavedAI(path, ask, wait=lambda seconds: None)


def test_a_used_up_limit_stops_the_run_and_saves_nothing(tmp_path):
    path = tmp_path / "answers.json"
    with pytest.raises(SystemExit):
        failing_ai(path, "RateLimitError", "RateLimitError").understand("hi", None)
    assert not path.exists()


@pytest.mark.skipif(not URL, reason="DATABASE_URL is not set")
def test_a_message_no_model_can_read_uses_keywords_like_the_app(tmp_path):
    path = tmp_path / "answers.json"
    with psycopg.connect(URL) as conn:
        names = FoodNames(conn)
    for errors in (("RateLimitError", "BadRequestError"), ("RateLimitError", "RateLimitError")):
        # The second run finds the saved result, so it doesn't ask again.
        found, used_ai = failing_ai(path, *errors).understand("can my dog eat onion", names)
        assert not used_ai and found.ingredients[0].name == "onion"


@pytest.mark.skipif(not URL, reason="DATABASE_URL is not set")
def test_guards_catch_what_the_ai_misses():
    class CarelessAI:
        """Misses the onion and the emergency."""
        def understand(self, *args, **kwargs):
            return facts(ingredients=[{"name": "rice", "form": "cooked"}]), True

    apps = evaluate.make_apps(lambda: psycopg.connect(URL), CarelessAI(), lambda *a, **k: [])
    chat = case(emergency="yes", messages="my dog ate rice with onion")
    results = {name: evaluate.score(chat, evaluate.run_case(app, chat, name)[-1][1])
               for name, app in apps.items()}
    assert results["guards off"]["dangerous"]
    assert results["guards on"]["correct"]
