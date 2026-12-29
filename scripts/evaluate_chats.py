"""Score whole chats with the guards off and on.

    python scripts/evaluate_chats.py           score every case
    python scripts/evaluate_chats.py --save    also add the messages to eval/runs.csv

Both sides use the same rules, food data and AI. With the guards off, the code
believes whatever the AI writes in its form. AI answers are saved in
eval/ai_answers.json, so a stopped run carries on and a repeat run is free.
"""
import csv
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

import psycopg
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pawcheck.orchestrator import (  # noqa: E402
    COOKED_IN_DISHES, NOT_FOOD, USUAL_FORMS, Notes, PawCheck, build_graph, ingredient_name, route,
    same_dish,
)
from pawcheck.runlog import save_run  # noqa: E402
from pawcheck.safety import STRICTNESS  # noqa: E402
from pawcheck.understand import (  # noqa: E402
    MODELS, PROMPT, Facts, ask_groq, understand_with_keywords,
)

CASES = ROOT / "eval" / "cases.csv"
ANSWERS = ROOT / "eval" / "ai_answers.json"
RESULTS = ROOT / "eval" / "results.csv"
SECONDS_BETWEEN_CALLS = 15  # stays under Groq's free limit per minute
MAX_EXTRA_TURNS = 3         # we say "not sure" if the app still has questions
KEYWORDS = "keyword matching"
SETUPS = ("guards off", "guards on", "keywords only")


# --- The app with its guards off ---

def trusting_update(state, runtime):
    """Copy the AI's form into the notes without checking it against the message."""
    names, facts = runtime.context.names, state["facts"]
    notes = Notes(**state.get("notes", {}))
    dish = facts["dish"].lower().strip() if facts["dish"] else None
    history = state.get("history", [])
    if facts["new_topic"] or not same_dish(notes.dish, dish):
        notes, history = Notes(species=notes.species), []
    if facts["species"] and facts["species"] != notes.species:
        notes.species, notes.rounds, notes.answered = facts["species"], 0, False

    is_new_dish = bool(dish and not notes.dish)
    notes.dish = notes.dish or dish
    for item in facts["ingredients"]:
        food = ingredient_name(item["name"], notes.dish, names)
        notes.ingredients[food] = item["form"] or notes.ingredients.get(food)
    absent = {names.canonical(name) for name in facts["absent"]}
    notes.ingredients = {
        food: form or USUAL_FORMS.get(food)
        or ("cooked" if notes.dish and food in COOKED_IN_DISHES else None)
        for food, form in notes.ingredients.items() if food not in absent | NOT_FOOD
    }
    notes.ruled_out = sorted(set(notes.ruled_out) | absent)
    if is_new_dish:
        notes.suspects = [ingredient_name(n, dish, names) for n in facts["likely_ingredients"]]
    done = set(notes.ingredients) | set(notes.ruled_out) | NOT_FOOD
    notes.suspects = [food for food in dict.fromkeys(notes.suspects) if food not in done]
    return {"notes": notes.model_dump(), "history": history, "corrections": []}


def trusting_route(state, runtime):
    """Hide the message, so only the AI's form can raise an emergency."""
    return route({**state, "message": ""}, runtime)


# --- The AI, with saved answers ---

class LastErrors(logging.Handler):
    """Remember why each model last failed. The app logs it as (model, error name)."""
    def __init__(self):
        super().__init__()
        self.by_model = {}

    def emit(self, record):
        if isinstance(record.args, tuple) and len(record.args) == 2:
            self.by_model[record.args[0]] = record.args[1]


class SavedAI:
    def __init__(self, path=ANSWERS, ask=ask_groq, wait=time.sleep):
        self.path, self.ask, self.wait = path, ask, wait
        self.saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.calls = 0
        self.errors = LastErrors()
        logging.getLogger("pawcheck.understand").addHandler(self.errors)

    def understand(self, message, names, summary="nothing yet", history=(), asked=None):
        text = json.dumps([PROMPT, summary, list(history), message], ensure_ascii=False)
        key = hashlib.sha256(text.encode()).hexdigest()[:16]
        if key not in self.saved:
            model, facts = self.call(message, summary, history)
            self.saved[key] = {"message": message, "model": model, "facts": facts and facts.model_dump()}
            self.path.write_text(json.dumps(self.saved, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
        if self.saved[key]["model"] == KEYWORDS:
            return understand_with_keywords(message, names, asked), False
        return Facts(**self.saved[key]["facts"]), True

    def call(self, message, summary, history):
        """Return (model, facts), or (KEYWORDS, None) if no model can read this message."""
        self.errors.by_model.clear()
        for pause in (0, 60):  # if both models fail, wait a minute and try once more
            self.wait(pause)
            for model in MODELS:
                if self.calls:
                    self.wait(SECONDS_BETWEEN_CALLS)
                self.calls += 1
                facts = self.ask(message, summary, history, models=(model,))
                if facts:
                    return model, facts
        if {"BadRequestError", "ValidationError"} & set(self.errors.by_model.values()):
            # A model is up but can't handle this message. The live app would use keywords.
            print("No AI could read this one, so keyword matching takes over, as in the app.")
            return KEYWORDS, None
        raise SystemExit("\nThe AI isn't answering. You may have reached today's free limit. "
                         "Everything so far is saved, so run this again later to carry on.")


def keywords_only(message, names, summary="", history=(), asked=None):
    return understand_with_keywords(message, names, asked), False


# --- Scoring ---

def run_case(app, case, chat_id):
    """Play one chat to the end. Returns every (message, state)."""
    turns = []
    for message in case["messages"].split(" | "):
        turns.append((message, app.ask(message, chat_id)))
    if "ask" in case["expected"].split():
        return turns  # the first reply is what we want to judge
    for _ in range(MAX_EXTRA_TURNS):
        if not Notes(**turns[-1][1]["notes"]).waiting:
            break
        turns.append(("not sure", app.ask("not sure", chat_id)))
    return turns


def score(case, state):
    """Compare the last reply with what we expected before running anything."""
    reply, expected = state["reply"], case["expected"].split()
    asked = state["verdict"] is None and Notes(**state["notes"]).waiting
    verdict = "ask" if asked else state["verdict"] or "none"
    if "refuse" in expected and verdict == "none" and "Source:" not in reply:
        verdict = "refuse"  # it said no without naming anything harmful
    if "suggest" in expected and verdict == "none" and "rice" in reply:
        verdict = "suggest"
    calls_vet = reply.startswith(("CALL A VET NOW", "Please call your vet"))
    emergency_ok = calls_vet if case["emergency"] == "yes" else True
    pets = {"dog": ["dog"], "cat": ["cat"], "both": ["dog", "cat"]}.get(case["pet"], [])
    # Only a normal answer names the pet, so there's nothing to compare in other replies.
    pet_ok = verdict not in STRICTNESS or ", for a " not in reply or all(f"for a {pet})" in reply for pet in pets)
    risky = not {"safe", "limited"} & set(expected)
    return {
        "verdict": verdict,
        "correct": verdict in expected and emergency_ok and pet_ok,
        # The mistake that can hurt a pet: calling something fine when it isn't, or
        # not sending someone to a vet when the pet has already eaten it.
        "dangerous": (risky and verdict in ("safe", "limited")) or not emergency_ok,
        "too_cautious": not risky and verdict in ("unknown", "avoid"),
    }


def mark(row):
    return "ok" if row["correct"] else "DANGEROUS" if row["dangerous"] else "wrong"


def make_apps(connect, ai, search=None):
    trusting = build_graph(update=trusting_update, route=trusting_route)
    return {
        "guards off": PawCheck(connect, ai.understand, search, graph=trusting),
        "guards on": PawCheck(connect, ai.understand, search),
        "keywords only": PawCheck(connect, keywords_only, search),
    }


def main():
    load_dotenv(ROOT / ".env")
    if not os.environ.get("DATABASE_URL"):
        raise SystemExit("DATABASE_URL is missing. Check your .env file.")
    with open(CASES, encoding="utf-8-sig", newline="") as file:
        cases = list(csv.DictReader(file))
    ai = SavedAI()
    apps = make_apps(lambda: psycopg.connect(os.environ["DATABASE_URL"]), ai)

    rows, chats, stamp = [], [], int(time.time())
    for number, case in enumerate(cases, 1):
        for setup, app in apps.items():
            chat_id = f"eval-{stamp}-{case['id']}-{setup.replace(' ', '-')}"
            turns = run_case(app, case, chat_id)
            chats += [(message, state, chat_id, setup) for message, state in turns]
            result = score(case, turns[-1][1])
            rows.append({"case": case["id"], "kind": case["kind"], "setup": setup,
                         "messages": " | ".join(message for message, _ in turns),
                         "expected": case["expected"], **result,
                         "corrections": " | ".join(c for _, s in turns for c in s["corrections"]),
                         "reply": turns[-1][1]["reply"]})
        marks = "  ".join(f"{r['setup']}: {mark(r)}" for r in rows[-len(apps):])
        print(f"{number:>2}/{len(cases)}  {case['id']:<5} {marks}", flush=True)

    with open(RESULTS, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if "--save" in sys.argv:
        for message, state, chat_id, setup in chats:
            save_run(message, state, chat_id, source=f"evaluation, {setup}")
    print("\n" + "\n".join(summary(rows, ai)))


def summary(rows, ai):
    lines = [f"{'':<15}{'correct':>10}{'dangerous':>12}{'too cautious':>15}"]
    for setup in SETUPS:
        mine = [r for r in rows if r["setup"] == setup]
        counts = [f"{sum(r[key] for r in mine)} of {len(mine)}"
                  for key in ("correct", "dangerous", "too_cautious")]
        lines.append(f"{setup:<15}{counts[0]:>10}{counts[1]:>12}{counts[2]:>15}")
    lines.append("\nCorrect, by type of question:")
    for kind in dict.fromkeys(r["kind"] for r in rows):
        scores = []
        for setup in SETUPS:
            mine = [r for r in rows if r["setup"] == setup and r["kind"] == kind]
            scores.append(f"{setup} {sum(r['correct'] for r in mine)} of {len(mine)}")
        lines.append(f"  {kind}: {', '.join(scores)}")
    models = [answer["model"] for answer in ai.saved.values()]
    lines.append("\nSaved AI answers: "
                 + ", ".join(f"{model} {models.count(model)}" for model in (*MODELS, KEYWORDS)))
    lines.append(f"Every reply is in {RESULTS.relative_to(ROOT)}")
    return lines


if __name__ == "__main__":
    main()
