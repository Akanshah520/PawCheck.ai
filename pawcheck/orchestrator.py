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
from pawcheck.safety import STRICTNESS, check_dish, strictest
from pawcheck.understand import (
    MAX_MESSAGE_LENGTH, asks_amount, clean_no, doubts_us, foods_ruled_out, form_in, names_a_meal,
    names_both_pets, names_pet_food, plain_yes, says_eaten, says_only, says_unwell, species_in, understand,
)
from pawcheck.urgency import why_call_now

MAX_ROUNDS = 2          # follow-up rounds before we settle for "unknown"
HISTORY_MESSAGES = 4    # recent messages the AI sees, so it understands "yes"
ADDS_MORE = re.compile(r"\b(actually|added|forgot|it (?:also )?(?:has|had|contains))\b")
USUAL_FORMS = {food: "cooked" for food in ("bread", "roti", "pancakes", "popcorn")}
USUAL_FORMS["raw yeast dough"] = "raw"
NEW_QUESTION = re.compile(
    r"^(?:and |so |ok |but )*(?:is|are|can|could|should|what about|how about|kya)\b")
SAME_DISH = re.compile(r"\b(?:it|this|that|these|those|with|in|isme|usme)\b")
COOKED_IN_DISHES = {"wheat flour"}  # on its own it could be raw, which is worse
# The AI sometimes lists the dish itself as an ingredient. These are all made of wheat flour.
FLOUR_DISHES = {"paratha", "naan", "samosa", "kachori", "puri", "poori"}
NOT_FOOD = {"water", "ice"}
# Some brands contain xylitol, which can kill a dog, and a jar without a label can't tell you.
LABEL_QUESTION = ("Does the peanut butter's label list xylitol, birch sugar or wood sugar? "
                  "If you can't check the label, just say you're not sure.")
ALWAYS_SUSPECT = ("onion", "garlic", "chilli", "salt")  # asked about any dish the AI has no ideas for
# "No label" is not a "no" to the label question.
NO_LABEL = re.compile(
    r"\b(?:no|without|bina)\s+(?:a |any |the )?label\b|\blabel (?:nahi|is gone|is missing)\b|"
    r"\b(?:\w+n'?t|not|cannot)\s+(?:have|see|read|check|find)\b")

HEADLINES = {
    "safe": "SAFE as a small treat",
    "limited": "LIMITED: a small amount only",
    "unknown": "UNKNOWN: I don't have enough information on this yet",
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
    wants_amount: bool = False               # they asked how much or how many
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
    corrections: list[str]  # what the guards fixed in this message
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


def ingredient_name(name, dish, names):
    """The food's usual name, with two shortcuts for things people cook at home."""
    food = names.canonical(name)
    if dish and food == "oil":  # only in a dish, because "oil" could also be tea tree oil
        return "cooking oil"
    if food in FLOUR_DISHES and food in (dish or "").split():
        return "wheat flour"
    return food


def same_dish(old, new):
    return not old or not new or old in new or new in old


def asks_about_one_food(message, names):
    """True for "is jaggery safe?", but not for "is it ok with jaggery?"."""
    text = message.lower().strip()
    return bool(NEW_QUESTION.search(text) and names.find(text) and not SAME_DISH.search(text))


def update_step(state: State, runtime: Runtime[Context]):
    """Merge the new facts into the notes, double-checking the AI as we go."""
    names, message, facts = runtime.context.names, state["message"], state["facts"]
    notes = Notes(**state.get("notes", {}))
    old_notes = notes.model_copy(deep=True)
    dish = facts["dish"].lower().strip() if facts["dish"] else None
    ai_foods = facts["ingredients"]
    typed = names.find(message)

    if doubts_emergency(state):  # same pet, same food. A new food can only add a worry.
        for food in typed:
            if food not in foods_ruled_out(message, names):
                notes.ingredients.setdefault(food, None)
        return {"notes": notes.model_dump(), "history": state["history"], "corrections": []}

    # A lone food we don't know, such as chikki, may be a dish. Ask what's in it before giving up.
    if state["used_ai"] and not dish and not notes.waiting and not typed and len(ai_foods) == 1:
        name = names.canonical(ai_foods[0]["name"])
        if name not in names.foods.values() and name not in NOT_FOOD:
            dish, ai_foods = name, []

    # A new dish starts a clean form. The pet stays the same until they say otherwise.
    other_dish = not same_dish(notes.dish, dish) and (
        facts["new_topic"] or not notes.waiting
        or (not notes.ingredients and species_in(message))  # "my cat wants onion rice"
    )
    # After an answer, a dish we haven't heard of is a new question, even if the AI misses it.
    # Guard: "actually it has onion" adds to the same dish, whatever the AI thinks.
    moved_on = (
        notes.answered
        and (facts["new_topic"] or (dish and not notes.dish) or asks_about_one_food(message, names))
        and not ADDS_MORE.search(message.lower())
    )
    history = state.get("history", [])
    if other_dish or moved_on:
        # "can I give 100 eggs?" after "boiled" still means boiled eggs.
        known = {f: notes.ingredients[f] for f in typed if notes.ingredients.get(f)}
        notes = Notes(species=notes.species, ingredients={} if dish else known)
        history = []  # or the AI may carry the last dish's ingredients into this one

    # Guard: if the message names exactly one pet, that beats the AI's guess.
    # If it names none, the AI can't quietly swap the pet we already have.
    named = species_in(message)
    if len(named) == 1:
        species = named[0]
    elif names_both_pets(message) or facts["species"] == "both":
        species = "both"  # checking one pet too many is safer than one too few
    elif facts["species"] == "other" and not named:
        species = "other"  # "my cow" must not get the last dog's answer
    elif named or notes.species is None:
        species = facts["species"]
    else:
        species = notes.species
    if species and species != notes.species:
        # Same food, different pet: keep the food and check it again from scratch.
        notes.species, notes.rounds, notes.answered = species, 0, False

    # Remember "how many" while we ask about the rest.
    notes.wants_amount = asks_amount(message) or (notes.waiting and notes.wants_amount)

    is_new_dish = bool(dish and not notes.dish)
    notes.dish = notes.dish or dish

    # Guard: a food is ruled out only if the person clearly said so. The AI's word isn't enough.
    absent = foods_ruled_out(message, names)
    if clean_no(message):  # a plain "no" covers the foods we just asked about
        absent |= {names.canonical(n) for n in facts["absent"]} & (set(notes.asked) - set(typed))

    if NO_LABEL.search(message.lower()) and "xylitol" not in typed:
        absent.discard("xylitol")

    if notes.waiting and says_only(message, names):  # "just onion and rice" rules out the rest
        absent |= set(notes.asked) - set(typed)

    for item in ai_foods:
        food = ingredient_name(item["name"], notes.dish, names)
        if food not in absent:
            notes.ingredients[food] = item["form"] or notes.ingredients.get(food)
    # Guard: foods typed in the message count even if the AI missed them.
    for food in typed:
        if food not in absent:
            notes.ingredients.setdefault(food, None)
    # Guard: we assume rice and bread are cooked, but never if the message says raw.
    if form_in(message) == "raw":
        for food in typed:
            if food in {*USUAL_FORMS, "white rice"} and food in notes.ingredients:
                notes.ingredients[food] = notes.ingredients[food] or "raw"
    # Guard: with one food in the message, "raw" or "unripe" must be about that food.
    if len(typed) == 1 and typed[0] in notes.ingredients and form_in(message) in ("raw", "unripe"):
        notes.ingredients[typed[0]] = form_in(message)
    # "choclate cake": the AI fixes the spelling, so its dish name shows the chocolate.
    for food in names.find(dish or ""):
        if food not in absent and food not in FLOUR_DISHES:
            notes.ingredients.setdefault(food, None)

    # Guard: a plain "yes" covers every food we asked about. The AI doesn't get to pick.
    if notes.waiting and plain_yes(message):
        for food in notes.asked:
            notes.ingredients.setdefault(food, None)

    # Without AI, a short reply like "cooked" answers for every food still missing its form.
    if notes.waiting and not state["used_ai"] and not typed and form_in(message):
        for food, form in notes.ingredients.items():
            notes.ingredients[food] = form or form_in(message)

    # We assume rice is cooked, but only when the AI read the message. Keywords can't tell that
    # a rice dish may hide onion, so they still ask.
    usual_forms = USUAL_FORMS | ({"white rice": "cooked"} if state["used_ai"] else {})
    notes.ingredients = {
        food: form or usual_forms.get(food)
        or ("cooked" if notes.dish and food in COOKED_IN_DISHES else None)
        for food, form in notes.ingredients.items() if food not in NOT_FOOD
    }

    # Once a food is confirmed in this dish, a later "no" can't quietly remove it.
    notes.ruled_out = sorted((set(notes.ruled_out) | absent) - set(notes.ingredients))
    if is_new_dish:  # only once per dish, or the AI invents new questions every round
        likely = [ingredient_name(n, dish, names) for n in facts["likely_ingredients"]]
        unknown_food = dish != (facts["dish"] or "").lower().strip()
        notes.suspects = list(dict.fromkeys(likely or ([] if unknown_food else ALWAYS_SUSPECT)))
    if "peanut butter" in notes.ingredients and notes.species != "cat":  # always a no for cats
        notes.suspects = list(dict.fromkeys([*notes.suspects, "xylitol"]))
    done = set(notes.ingredients) | set(notes.ruled_out) | NOT_FOOD
    notes.suspects = [food for food in notes.suspects if food not in done]
    return {
        "notes": notes.model_dump(), "history": history,
        "corrections": find_corrections(state, names, absent, old_notes) if state["used_ai"] else [],
    }


def find_corrections(state, names, absent, old_notes):
    """List what the AI got wrong in this message, so we can count it and find out why."""
    message, facts = state["message"], state["facts"]
    ai_foods = {names.canonical(item["name"]) for item in facts["ingredients"]}
    ai_absent = {names.canonical(name) for name in facts["absent"]}
    ai_species = facts["species"]
    named = species_in(message)
    found = []

    if len(named) == 1 and ai_species != named[0]:
        found.append(f"pet: message says {named[0]}, AI said {ai_species}")
    elif not named and old_notes.species and ai_species not in (None, "both", "other", old_notes.species):
        found.append(f"pet: AI swapped {old_notes.species} for {ai_species}")

    if names_both_pets(message) and ai_species in ("dog", "cat"):
        found.append(f"pet: message names both, AI said {ai_species}")

    in_dish_name = set(names.find(facts["dish"] or ""))
    for food in names.find(message):
        if food not in ai_foods | ai_absent | absent | in_dish_name:
            found.append(f"food: AI missed {food}")
    # Only foods we know or asked about matter here. We can't check the rest in the message.
    checkable = set(names.foods.values()) | set(old_notes.asked)
    for food in sorted((ai_absent & checkable) - absent - set(old_notes.ruled_out)):
        found.append(f"no: AI ruled out {food}, but the person didn't")
    if old_notes.waiting and plain_yes(message):
        for food in old_notes.asked:
            if food not in ai_foods:
                found.append(f"yes: AI left out {food}")
    if (says_eaten(message) or says_unwell(message)) and not (
        facts["already_eaten"] or facts["unwell"]
    ):
        found.append("emergency: AI missed it")
    return found


def worrying(conn, notes):
    """Suspects that could change the answer for this pet."""
    found = []
    for pet in notes.pets if notes.suspects else []:
        result = check_dish(conn, pet, [(food, None) for food in notes.suspects])
        found += [i.typed_name for i in result.ingredients if i.verdict in ("avoid", "unknown")]
    return list(dict.fromkeys(found))


def needs_label(notes, suspects):
    return "peanut butter" in notes.ingredients and "xylitol" in suspects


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
    others = suspects
    if needs_label(notes, suspects):
        others = [food for food in suspects if food != "xylitol"]
        if "xylitol" not in notes.asked:  # they can't check the label twice
            questions.append(LABEL_QUESTION)
    if others:
        foods = ", ".join(others)
        if notes.rounds == 0:
            questions.append(f"Does the {notes.dish} have any of these: {foods}?")
        else:
            questions.append(f"Which of these are in the {notes.dish}: {foods}? "
                             "It's fine to say you're not sure.")
    if notes.dish and not notes.ingredients:
        questions.append(f"What else is in the {notes.dish}?" if suspects
                         else f"I don't know {notes.dish} yet. What is it made of?")
    return questions, suspects


def route(state: State, runtime: Runtime[Context]):
    facts, notes, message = state["facts"], Notes(**state["notes"]), state["message"]
    # Guard: either the AI or the keywords can raise an emergency.
    if facts["already_eaten"] or facts["unwell"] or says_eaten(message) or says_unwell(message):
        return "emergency"
    if doubts_emergency(state):
        return "emergency"
    names_food = bool(facts["ingredients"] or facts["dish"] or runtime.context.names.find(message))
    if names_pet_food(message) and not runtime.context.names.find(message):
        return "pet_food"
    if (facts["intent"] == "off_topic" and not names_food and not notes.waiting
            and not names_a_meal(message)):
        return "off_topic"
    if notes.species == "other":
        return "other_pet"
    about_amount = notes.wants_amount and notes.ingredients
    if facts["intent"] == "question" and not names_food and notes.species and not about_amount:
        return "explain"
    questions, _ = open_questions(runtime.context.conn, notes)
    return "ask" if questions and notes.rounds < MAX_ROUNDS else "answer"


def doubts_emergency(state):
    """True for "is it really serious?" right after we said to call a vet now."""
    history = state.get("history") or [{"content": ""}]
    return history[-1]["content"].startswith("CALL A VET NOW") and doubts_us(state["message"])


def emergency_step(state: State, runtime: Runtime[Context]):
    """No questions here. Time matters more than detail."""
    notes = Notes(**state["notes"])
    results = [
        check_dish(runtime.context.conn, pet, list(notes.ingredients.items())) for pet in notes.pets
    ]
    verdict = strictest(r.verdict for r in results)
    if notes.suspects or not notes.ingredients or notes.species == "other":
        verdict = strictest([verdict, "unknown"])
    unwell = state["facts"]["unwell"] or says_unwell(state["message"])
    doubts = doubts_emergency(state)

    if unwell or any(r.is_poison for r in results):
        lines = ["CALL A VET NOW. Do not wait for symptoms to appear or get worse."]
        if doubts:
            lines = ["CALL A VET NOW. Yes, this is serious"
                     + ("." if unwell else ", even if your pet looks fine.")]
    elif verdict in ("avoid", "unknown"):
        lines = ["Please call your vet to be sure. I can't confirm that this was safe."]
    else:
        lines = ["What you've told me is usually fine in a small amount. "
                 "Call your vet if your pet seems unwell."]
    if unwell or verdict in ("avoid", "unknown"):
        lines += [
            why_call_now(results, unwell),
            *(what_it_does(results, runtime.context) if doubts else []),
            "Tell them what was eaten, how much and when. Keep any packaging.",
            "Don't make your pet vomit unless the vet tells you to.",
        ]
    worst = max(results, key=lambda r: STRICTNESS.index(r.verdict))
    lines += reasons(worst, only=("avoid",))
    hidden = worrying(runtime.context.conn, notes)
    if hidden:
        lines.append(f"- It may also contain {', '.join(hidden)}. Tell the vet if it did.")
    notes.answered, notes.asked = True, []
    return {"reply": "\n".join(lines), "notes": notes.model_dump(), "verdict": verdict}


def what_it_does(results, context):
    """For someone who doubts us: what the poison does, and where it hides."""
    for result in results:
        for item in result.ingredients:
            if item.is_poison:
                name, pet = item.rule.food.lower(), result.species
                notes = context.search(context.conn, f"why is {name} poisonous to {pet}s", pet)
                notes = [n for n in notes if mentions(n.text, name)]
                notes.sort(key=lambda n: not n.key.endswith("-why"))  # what it is, before its signs
                for note in notes[:1]:
                    return [f"What it does: {about_pet(note.text, pet)} ({note.publisher}, {note.url})"]
    return []


def off_topic_step(state: State):
    return {"reply": "I can only help with what cats and dogs can eat. "
                     'Try something like "Can my dog have aloo gobi?"'}


def other_pet_step(state: State):
    return {"reply": "I only know about cats and dogs, so I can't check food for other animals. "
                     "Please ask a vet."}


def pet_food_step(state: State):
    return {"reply": "I check human food, so I have no data on packaged pet food. "
                     "Your vet can help you choose one."}


def explain_step(state: State, runtime: Runtime[Context]):
    notes = Notes(**state["notes"])
    question = " ".join([state["message"], *notes.ingredients])
    passages = list(dict.fromkeys(
        p for pet in notes.pets
        for p in runtime.context.search(runtime.context.conn, question, pet)
    ))
    if not passages:
        return {"reply": "I don't have information on that yet. Please ask your vet."}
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

    if not notes.ingredients and not notes.dish:
        return {"reply": "I couldn't work out which food you mean. Please name one food or dish.",
                "notes": notes.model_dump(), "verdict": "unknown"}

    answers = [answer_for(pet, notes, runtime.context) for pet in notes.pets]
    return {
        "reply": "\n\n".join(text for _, text in answers),
        "notes": notes.model_dump(),
        "verdict": strictest(verdict for verdict, _ in answers),
    }


def answer_for(pet, notes, context):
    """Return (verdict, text) for one pet."""
    result = check_dish(context.conn, pet, list(notes.ingredients.items()))
    unsure = worrying(context.conn, notes)
    verdict = strictest([result.verdict, "unknown"]) if unsure else result.verdict
    if needs_label(notes, unsure):
        verdict = "avoid"  # peanut butter with no label to check isn't worth the risk

    what = notes.dish or ", ".join(notes.ingredients)
    # Guard: "safe" never means "any amount". Without a sourced limit, we can't approve one.
    no_limit = [i.typed_name for i in result.ingredients if i.rule and not i.rule.max_amount]
    unsure_amount = notes.wants_amount and verdict in ("safe", "limited") and bool(no_limit)
    if unsure_amount:
        verdict, what = "unknown", f"that amount of {what}"

    lines = [f"{HEADLINES[verdict]}. ({what}, for a {pet})", *reasons(result)]
    if unsure_amount:
        lines.append(f"- I have no sourced limit for {', '.join(no_limit)}, so I can't tell you "
                     "how much is fine. Your vet can.")
        for note in context.search(context.conn, f"how many treats can a {pet} have a day", pet)[:1]:
            lines.append(f"{note.text} ({note.publisher}, {note.url})")
    maybe_poison = []
    if unsure:
        lines.append(f"- It may also contain {', '.join(unsure)}, and I couldn't rule that out.")
        maybe = check_dish(context.conn, pet, [(food, None) for food in unsure])
        maybe_poison = [i.typed_name for i in maybe.ingredients if i.is_poison]
        if maybe_poison:
            lines.append(f"- Poisonous to {pet}s: {', '.join(maybe_poison)}. "
                         "Check the label or ask whoever made it.")
            if not result.is_poison:
                lines.append("If your pet has already eaten this, call a vet to be sure.")
    if result.is_poison:
        food = next(i for i in result.ingredients if i.is_poison)
        question = f"why is {food.typed_name} poisonous to {pet}s"
        notes_about_it = [n for n in context.search(context.conn, question, pet)
                          if mentions(n.text, food.rule.food)]
        for note in notes_about_it[:1]:
            lines.append(f"Why: {about_pet(note.text, pet)} ({note.publisher}, {note.url})")
        only_salt = all(i.rule.food.lower() == "salt" for i in result.ingredients if i.is_poison)
        if only_salt and pet == "dog" and not maybe_poison:
            # Merck: dogs show signs from 2-3 g of salt per kg. We have no figure for cats.
            lines.append("If your dog has eaten a lot of this or seems unwell, call a vet now.")
        else:
            lines.append("If your pet has already eaten this, call a vet now.")
    return verdict, "\n".join(lines)


def mentions(text, food):
    """True if the text names the food. A similar note about another food explains nothing."""
    words = [word.rstrip("s") for word in re.findall(r"[a-z]{3,}", food.lower())]
    return any(re.search(rf"\b{word}", text.lower()) for word in words)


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

def build_graph(update=update_step, route=route):
    """The evaluation swaps in its own update and route, to see what the guards change."""
    graph = StateGraph(State, context_schema=Context)
    graph.add_node("understand", understand_step)
    graph.add_node("update", update)
    endings = {
        "emergency": emergency_step, "off_topic": off_topic_step, "other_pet": other_pet_step,
        "pet_food": pet_food_step,
        "explain": explain_step, "ask": ask_step, "answer": answer_step,
    }
    for name, step in endings.items():
        graph.add_node(name, step)
        graph.add_edge(name, END)
    graph.add_edge(START, "understand")
    graph.add_edge("understand", "update")
    graph.add_conditional_edges("update", route, list(endings))
    # Working memory lives in RAM only. The web app also saves each turn (chat_log.py).
    return graph.compile(checkpointer=InMemorySaver())


class PawCheck:
    """The whole app behind one method: ask()."""

    def __init__(self, connect, understand=understand, search=None, graph=None):
        self.connect = connect
        self.understand = understand
        if search is None:
            from pawcheck.knowledge import search  # loads the embedding model
        self.search = search
        with connect() as conn:
            self.names = FoodNames(conn)
        self.graph = graph or build_graph()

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
