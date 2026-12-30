"""Find food names in a sentence, using the food_aliases table."""
import re


class FoodNames:
    """Every known name, such as pyaz, mapped to its food, such as onion."""

    def __init__(self, conn):
        self.foods = dict(conn.execute(
            "SELECT a.alias, lower(f.name) FROM food_aliases a JOIN foods f USING (food_key)"
        ).fetchall())
        # "sugar-free gum" is often typed without the hyphen.
        for name in [n for n in self.foods if "-" in n]:
            self.foods.setdefault(name.replace("-", " "), self.foods[name])
        # Longest first, so "sweet potato" is found before "potato".
        names = "|".join(re.escape(n) for n in sorted(self.foods, key=len, reverse=True))
        self.pattern = re.compile(rf"\b({names})\b")

    def canonical(self, name):
        """pyaz -> onion. A name we don't know is only tidied up."""
        name = " ".join(name.lower().split())
        return self.foods.get(name, name)

    def find(self, text):
        """Return the foods named in the text, in order and without repeats."""
        found = (self.foods[match] for match in self.pattern.findall(text.lower()))
        return list(dict.fromkeys(found))

    def remove(self, text):
        """Return the text without its food names."""
        return self.pattern.sub(" ", text.lower())
