"""Run one chat: understand, ask if needed, check, explain.

    understand -> update -> emergency | off_topic | explain | ask | answer

The AI only fills in facts. Every guard below follows one rule: the AI can add
a worry, but it can never remove one.
"""
import re
from dataclasses import dataclass
from typing import Any, Callable, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel

from pawcheck.names import FoodNames
from pawcheck.safety import check_dish, strictest
from pawcheck.understand import (
    MAX_MESSAGE_LENGTH, clean_no, foods_ruled_out, form_in, plain_yes, says_eaten,
    says_unwell, species_in, understand,
)

MAX_ROUNDS = 2          # follow-up rounds before we settle for "unknown"
HISTORY_MESSAGES = 4    # recent messages the AI sees, so it understands "yes"
ADDS_MORE = re.compile(r"\b(actually|added|forgot|it (?:also )?(?:has|had|contains))\b")
ALWAYS_SUSPECT = ("onion", "garlic", "chilli", "salt")  # asked about any dish the AI has no ideas for

HEADLINES = {
    "safe": "SAFE as a small treat",
    "limited": "LIMITED: a small amount only",
    "unknown": "UNKNOWN: I can't say this is safe",
    "avoid": "AVOID: please don't feed this",
}


class Notes(BaseModel):
    """The form we fill in during one chat. This is the session memory."""
    species: str | None = None
    dish: str | None = None
    ingredients: dict[str, str | None] = {}  # food -> form, or None if not known
    suspects: list[str] = []                 # may be in the dish, not confirmed
    ruled_out: list[str] = []                # the person said these are not in it
    asked: list[str] = []                    # foods in our last question
    rounds: int = 0
    answered: bool = False

    @property
    def waiting(self):
        """True while we wait for a reply to a question."""
        return self.rounds > 0 and not self.answered

    @property
    def pets(self):
        return [self.species] if self.species in ("dog", "cat") else ["dog", "cat"]


class State(TypedDict, total=False):
    message: str
    history: list[dict]
    notes: dict
    facts: dict
    used_ai: bool
    reply: str
    verdict: str | None


@dataclass
class Context:
    """Things each step needs that should not be saved in the chat's memory."""
    conn: Any
    names: FoodNames
    understand: Callable
    search: Callable


# --- Steps ---

def understand_step(state: State, runtime: Runtime[Context]):
    notes = Notes(**state.get("notes", {}))
    facts, used_ai = runtime.context.understand(
        state["message"], runtime.context.names, notes.model_dump_json(),
        state.get("history", [])[-HISTORY_MESSAGES:],
        notes.asked if notes.waiting else None,
    )
    return {"facts": facts.model_dump(), "used_ai": used_ai, "verdict": None}


def same_dish(old, new):
    return not old or not new or old in new or new in old


def update_step(state: State, runtime: Runtime[Context]):
    """Merge the new facts into the notes, double-checking the AI as we go."""
    names, message, facts = runtime.context.names, state["message"], state["facts"]
    notes = Notes(**state.get("notes", {}))
    dish = facts["dish"].lower().strip() if facts["dish"] else None

    # A new dish starts a clean form. The pet stays the same until they say otherwise.
    other_dish = not same_dish(notes.dish, dish) and (facts["new_topic"] or not notes.waiting)
    # Guard: "actually it has onion" adds to the same dish, whatever the AI thinks.
    moved_on = notes.answered and facts["new_topic"] and not ADDS_MORE.search(message.lower())
    history = state.get("history", [])
    if other_dish or moved_on:
        notes = Notes(species=notes.species)
        history = []  # or the AI may carry the last dish's ingredients into this one

    # Guard: if the message names exactly one pet, that beats the AI's guess.
    # If it names none, the AI can't quietly swap the pet we already have.
    named = species_in(message)
    if len(named) == 1:
        species = named[0]
    elif named or notes.species is None:
        species = facts["species"]
    else:
        species = notes.species
    if species and species != notes.species:
        # Same food, different pet: keep the food and check it again from scratch.
        notes.species, notes.rounds, notes.answered = species, 0, False

    notes.dish = notes.dish or dish

    # Guard: a food is ruled out only if the person clearly said so. The AI's word isn't enough.
    typed = names.find(message)
    absent = foods_ruled_out(message, names)
    if clean_no(message):  # a plain "no" covers the foods we just asked about
        absent |= {names.canonical(n) for n in facts["absent"]} & (set(notes.asked) - set(typed))

    for item in facts["ingredients"]:
        food = names.canonical(item["name"])
        if food not in absent:
            notes.ingredients[food] = item["form"] or notes.ingredients.get(food)
    # Guard: foods typed in the message count even if the AI missed them.
    for food in typed:
        if food not in absent:
            notes.ingredients.setdefault(food, None)

    # Guard: a plain "yes" covers every food we asked about. The AI doesn't get to pick.
    if notes.waiting and plain_yes(message):
        for food in notes.asked:
            notes.ingredients.setdefault(food, None)

    # Without AI, a short reply like "cooked" answers for every food still missing its form.
    if notes.waiting and not state["used_ai"] and not typed and form_in(message):
        for food, form in notes.ingredients.items():
            notes.ingredients[food] = form or form_in(message)

    # Once a food is confirmed in this dish, a later "no" can't quietly remove it.
    notes.ruled_out = sorted((set(notes.ruled_out) | absent) - set(notes.ingredients))
    if notes.dish:
        likely = [names.canonical(n) for n in facts["likely_ingredients"]]
        if not likely and not notes.suspects and not notes.ruled_out:
            likely = list(ALWAYS_SUSPECT)
        notes.suspects = list(dict.fromkeys(notes.suspects + likely))
    done = set(notes.ingredients) | set(notes.ruled_out)
    notes.suspects = [food for food in notes.suspects if food not in done]
    return {"notes": notes.model_dump(), "history": history}


def worrying(conn, notes):
    """Suspects that could change the answer for this pet."""
    found = []
    for pet in notes.pets if notes.suspects else []:
        result = check_dish(conn, pet, [(food, None) for food in notes.suspects])
        found += [i.typed_name for i in result.ingredients if i.verdict in ("avoid", "unknown")]
    return list(dict.fromkeys(found))


def open_questions(conn, notes):
    """Return (questions, foods asked about)."""
    if not notes.ingredients and not notes.dish:
        which = "Which food or dish would you like to check?"
        return ([which] if notes.species else [which, "And is it for a cat or a dog?"]), []
    questions = [] if notes.species else ["Is this for a cat or a dog?"]
    results = [check_dish(conn, pet, list(notes.ingredients.items())) for pet in notes.pets]
    if notes.ingredients and all(r.verdict == "avoid" for r in results):
        return questions, []  # already a clear no, so more questions would waste time
    questions += dict.fromkeys(i.question for r in results for i in r.ingredients if i.question)
    suspects = worrying(conn, notes)
    if suspects:
        foods = ", ".join(suspects)
        if notes.rounds == 0:
            questions.append(f"Does the {notes.dish} have any of these: {foods}?")
        else:
            questions.append(f"Which of these are in the {notes.dish}: {foods}? "
                             "It's fine to say you're not sure.")
    if notes.dish and not notes.ingredients:
        questions.append(f"What else is in the {notes.dish}?")
    return questions, suspects


def route(state: State, runtime: Runtime[Context]):
    facts, notes, message = state["facts"], Notes(**state["notes"]), state["message"]
    # Guard: either the AI or the keywords can raise an emergency.
    if facts["already_eaten"] or facts["unwell"] or says_eaten(message) or says_unwell(message):
        return "emergency"
    names_food = bool(facts["ingredients"] or facts["dish"] or runtime.context.names.find(message))
    if facts["intent"] == "off_topic" and not names_food and not notes.waiting:
        return "off_topic"
    if notes.species == "other":
        return "other_pet"
    if facts["intent"] == "question" and not names_food and notes.species:
        return "explain"
    questions, _ = open_questions(runtime.context.conn, notes)
    return "ask" if questions and notes.rounds < MAX_ROUNDS else "answer"


def emergency_step(state: State, runtime: Runtime[Context]):
    """No questions here. Time matters more than detail."""
    notes = Notes(**state["notes"])
    results = [
        check_dish(runtime.context.conn, pet, list(notes.ingredients.items())) for pet in notes.pets
    ]
    verdict = strictest(r.verdict for r in results)
    if notes.suspects or notes.species == "other":
        verdict = strictest([verdict, "unknown"])
    unwell = state["facts"]["unwell"] or says_unwell(state["message"])

    if unwell or any(r.is_poison for r in results):
        lines = ["CALL A VET NOW. Do not wait for symptoms to appear or get worse."]
    elif verdict in ("avoid", "unknown"):
        lines = ["Please call your vet to be sure. I can't confirm that this was safe."]
    else:
        lines = ["What you've told me is usually fine in a small amount. "
                 "Call your vet if your pet seems unwell."]
    if unwell or verdict in ("avoid", "unknown"):
        lines += [
            "Tell them what was eaten, how much and when. Keep any packaging.",
            "Don't make your pet vomit unless the vet tells you to.",
        ]
    lines += reasons(results[0], only=("avoid",))
    notes.answered, notes.asked = True, []
    return {"reply": "\n".join(lines), "notes": notes.model_dump(), "verdict": verdict}


def off_topic_step(state: State):
    return {"reply": "I can only help with what cats and dogs can eat. "
                     'Try something like "Can my dog have aloo gobi?"'}


def other_pet_step(state: State):
    return {"reply": "I only know about cats and dogs, so I can't check food for other animals. "
                     "Please ask a vet."}


def explain_step(state: State, runtime: Runtime[Context]):
    notes = Notes(**state["notes"])
    question = " ".join([state["message"], *notes.ingredients])
    passages = runtime.context.search(runtime.context.conn, question, notes.species)
    if not passages:
        return {"reply": "I don't have a vet note that answers that. Please ask your vet."}
    return {"reply": "\n".join(f"- {p.text}\n  Source: {p.publisher}, {p.url}" for p in passages)}


def ask_step(state: State, runtime: Runtime[Context]):
    notes = Notes(**state["notes"])
    questions, asked = open_questions(runtime.context.conn, notes)
    notes.asked, notes.answered = asked, False
    notes.rounds += 1
    return {"reply": "\n".join(questions), "notes": notes.model_dump()}


def answer_step(state: State, runtime: Runtime[Context]):
    notes = Notes(**state["notes"])
    notes.answered, notes.asked = True, []
    if notes.species is None:
        return {"reply": "I need to know if it's a cat or a dog before I can check.",
                "notes": notes.model_dump(), "verdict": "unknown"}

    conn = runtime.context.conn
    result = check_dish(conn, notes.species, list(notes.ingredients.items()))
    unsure = worrying(conn, notes)
    verdict = strictest([result.verdict, "unknown"]) if unsure else result.verdict

    what = notes.dish or ", ".join(notes.ingredients) or "this"
    lines = [f"{HEADLINES[verdict]}. ({what}, for a {notes.species})", *reasons(result)]
    if unsure and verdict == "unknown":
        lines.append(f"- It may also contain {', '.join(unsure)}, and I couldn't rule that out.")
    if result.is_poison:
        food = next(i for i in result.ingredients
                    if i.verdict == "avoid" and i.rule.hazard_type == "poison")
        question = f"why is {food.typed_name} poisonous to {notes.species}s"
        for note in runtime.context.search(conn, question, notes.species)[:1]:
            lines.append(f"Why: {about_pet(note.text, notes.species)} ({note.publisher}, {note.url})")
        lines.append("If your pet has already eaten this, call a vet now.")
    lines.append("This is based only on the ingredients you told me about.")
    return {"reply": "\n".join(lines), "notes": notes.model_dump(), "verdict": verdict}


def about_pet(text, species):
    """Drop sentences that are only about the other pet."""
    other = "cat" if species == "dog" else "dog"
    kept = [
        sentence for sentence in re.split(r"(?<=[.!?])\s+", text)
        if re.search(rf"\b{species}s?\b", sentence, re.IGNORECASE)
        or not re.search(rf"\b{other}s?\b", sentence, re.IGNORECASE)
    ]
    return " ".join(kept) or text


def reasons(result, only=None):
    """One line for each ingredient, with its source."""
    lines = []
    for item in result.ingredients:
        if only and item.verdict not in only:
            continue
        name = f"{item.typed_name} ({item.form})" if item.form else item.typed_name
        line = f"- {name}: {item.verdict.upper()}. {item.reason}"
        if item.rule and item.rule.max_amount:
            line += f" Amount: {item.rule.max_amount}."
        if item.rule and item.rule.preparation:
            line += f" How to serve: {item.rule.preparation}."
        if item.rule and item.rule.source_url:
            line += f" Source: {item.rule.source_url}"
        lines.append(line)
    return lines


# --- The graph ---

def build_graph():
    graph = StateGraph(State, context_schema=Context)
    graph.add_node("understand", understand_step)
    graph.add_node("update", update_step)
    endings = {
        "emergency": emergency_step, "off_topic": off_topic_step, "other_pet": other_pet_step,
        "explain": explain_step, "ask": ask_step, "answer": answer_step,
    }
    for name, step in endings.items():
        graph.add_node(name, step)
        graph.add_edge(name, END)
    graph.add_edge(START, "understand")
    graph.add_edge("understand", "update")
    graph.add_conditional_edges("update", route, list(endings))
    # Memory lives in RAM only, so every chat is forgotten when the app stops.
    return graph.compile(checkpointer=InMemorySaver())


class PawCheck:
    """The whole app behind one method: ask()."""

    def __init__(self, connect, understand=understand, search=None):
        self.connect = connect
        self.understand = understand
        if search is None:
            from pawcheck.knowledge import search  # loads the embedding model
        self.search = search
        with connect() as conn:
            self.names = FoodNames(conn)
        self.graph = build_graph()

    def ask(self, message, chat_id):
        """Answer one message. The same chat_id continues the same chat."""
        message = message.strip()[:MAX_MESSAGE_LENGTH]
        config = {"configurable": {"thread_id": chat_id}}
        # A fresh connection each time, because Neon closes idle ones.
        with self.connect() as conn:
            context = Context(conn, self.names, self.understand, self.search)
            state = self.graph.invoke({"message": message}, config, context=context)
        history = state.get("history", []) + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": state["reply"]},
        ]
        self.graph.update_state(config, {"history": history})
        return state
