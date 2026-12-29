"""Decide whether a dish is safe for a cat or dog. Rules only, no AI.

The database holds the facts. This file only combines them, and when anything
is missing the answer is "unknown", never "safe".
"""
from dataclasses import dataclass

# Strictest last. A dish is only as safe as its worst ingredient.
STRICTNESS = ["safe", "limited", "unknown", "avoid"]
SPECIES = ("cat", "dog")
FORMS = ("raw", "cooked", "fried", "canned", "powdered", "ripe", "unripe")

# An "any" row that allows a food covers only plain forms. Frying adds oil and
# canning adds salt, so those need a row of their own.
PLAIN_FORMS = ("raw", "cooked", "ripe")

QUERY = """
    SELECT a.alias, f.name, s.form, s.verdict, s.hazard_type,
           s.max_amount, s.preparation, s.reason, src.url
    FROM food_aliases a
    JOIN foods f         ON f.food_key = a.food_key
    JOIN food_safety s   ON s.food_key = a.food_key
    LEFT JOIN sources src ON src.source_key = s.source_key
    WHERE s.species = %s AND a.alias = ANY(%s)
"""


@dataclass(frozen=True)
class Rule:
    """One row of food_safety."""
    food: str
    form: str
    verdict: str
    hazard_type: str | None = None
    max_amount: str | None = None
    preparation: str | None = None
    reason: str = ""
    source_url: str | None = None


@dataclass(frozen=True)
class IngredientResult:
    """The answer for one ingredient, using the name the person typed."""
    typed_name: str
    form: str | None
    verdict: str
    reason: str
    rule: Rule | None = None
    question: str | None = None

    @property
    def is_poison(self):
        """True when this food is poisonous, not just a bad idea."""
        return bool(self.verdict == "avoid" and self.rule and self.rule.hazard_type == "poison")


@dataclass(frozen=True)
class DishResult:
    species: str
    verdict: str
    ingredients: list[IngredientResult]

    @property
    def is_poison(self):
        return any(i.is_poison for i in self.ingredients)


def strictest(verdicts):
    """Return the worst verdict. An empty list is unknown, not safe."""
    return max(verdicts, key=STRICTNESS.index, default="unknown")


def rule_applies(rule, form):
    if rule.form == form:
        return True
    if rule.form == "any":
        return rule.verdict == "avoid" or form in PLAIN_FORMS
    return False


NO_INFORMATION = "I don't have information on this food yet."


def judge(typed_name, form, rules):
    """Pick the verdict for one ingredient from its database rows."""
    if not rules:
        return IngredientResult(typed_name, form, "unknown", NO_INFORMATION)

    if form is None:
        # "any" rows need no form. Otherwise raw and cooked may differ, so ask.
        if any(rule.form != "any" for rule in rules):
            known = ", ".join(sorted({rule.form for rule in rules if rule.form != "any"}))
            return IngredientResult(
                typed_name, form, "unknown", "The answer depends on how it was prepared.",
                question=f"How was the {typed_name} prepared? For example: {known}.",
            )
        matching = rules
    else:
        matching = [rule for rule in rules if rule_applies(rule, form)]
        # Ripe fruit is ordinary raw fruit, unless ripeness matters, as it does for tomato.
        if form == "ripe" and not matching and all(rule.form != "unripe" for rule in rules):
            matching = [rule for rule in rules if rule.form == "raw"]

    if not matching:
        return IngredientResult(
            typed_name, form, "unknown", f"I don't have information on this food when it is {form}."
        )
    worst = max(matching, key=lambda rule: STRICTNESS.index(rule.verdict))
    no_source = worst.verdict == "unknown" and not worst.source_url
    reason = NO_INFORMATION if no_source else worst.reason
    return IngredientResult(typed_name, form, worst.verdict, reason, rule=worst)


def check_dish(conn, species, ingredients):
    """Check every ingredient and combine the answers.

    ingredients is a list of (name, form) pairs. Use None when the form is not known:
        check_dish(conn, "cat", [("chicken", "cooked"), ("pyaz", None)])
    """
    if species not in SPECIES:
        raise ValueError(f"species must be cat or dog, not {species!r}")
    for _, form in ingredients:
        if form is not None and form not in FORMS:
            raise ValueError(f"form must be one of {', '.join(FORMS)}, not {form!r}")

    # "  Hari   Mirch " and "hari mirch" should find the same food.
    aliases = [" ".join(name.lower().split()) for name, _ in ingredients]

    # One query for the whole dish, because each trip to the database is slow.
    rules = {}
    for alias, *columns in conn.execute(QUERY, (species, aliases)).fetchall():
        rules.setdefault(alias, []).append(Rule(*columns))

    results = [
        judge(name, form, rules.get(alias, []))
        for alias, (name, form) in zip(aliases, ingredients)
    ]
    return DishResult(species, strictest(r.verdict for r in results), results)
