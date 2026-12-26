"""Find vet guidance that explains an answer.

This is the "retrieval" in RAG. It only explains. It never decides whether a
food is safe: that is the job of safety.py.
"""
import re
from dataclasses import dataclass
from functools import lru_cache

from fastembed import TextEmbedding
from pgvector.psycopg import register_vector

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Both numbers were chosen with the "tune" questions in data/guidance_questions.csv.
# Passages less similar than this are treated as "nothing relevant found".
MIN_SIMILARITY = 0.50
# Passages this far behind the best match are dropped too. They are usually about
# something else, and unrelated text would confuse a model that reads it later.
MAX_GAP = 0.10

# <=> is pgvector's cosine distance, so 1 minus it is similarity.
QUERY = """
    SELECT guidance_key, text, publisher, url, 1 - (embedding <=> %(vector)s) AS similarity
    FROM guidance
    WHERE species IN (%(species)s, 'both')
    ORDER BY embedding <=> %(vector)s
    LIMIT %(limit)s
"""


@dataclass(frozen=True)
class Passage:
    key: str
    text: str
    publisher: str
    url: str
    similarity: float


@lru_cache(maxsize=1)
def get_model():
    """Load the model once. The first ever run downloads it (about 90 MB)."""
    return TextEmbedding(MODEL_NAME)


def embed(texts):
    """Turn each text into a list of 384 numbers. Similar meanings sit close together."""
    return list(get_model().embed(texts))


def translate_names(conn, question):
    """Replace names like "pyaz" with "onion", because the model only knows English."""
    names = dict(conn.execute(
        """SELECT a.alias, lower(f.name) FROM food_aliases a JOIN foods f USING (food_key)
           WHERE a.language <> 'en'"""
    ).fetchall())
    # Longest first, so "hari mirch" is matched before "mirch" could be.
    pattern = "|".join(re.escape(name) for name in sorted(names, key=len, reverse=True))
    return re.sub(rf"\b({pattern})\b", lambda m: names[m.group(1)], question.lower())


def search(conn, question, species, limit=3):
    """Return the most relevant passages, or an empty list if none are close enough."""
    register_vector(conn)
    vector = embed([translate_names(conn, question)])[0]
    rows = conn.execute(QUERY, {"vector": vector, "species": species, "limit": limit}).fetchall()
    passages = [Passage(*row) for row in rows]  # best match first
    if not passages:
        return []
    cutoff = max(MIN_SIMILARITY, passages[0].similarity - MAX_GAP)
    return [p for p in passages if p.similarity >= cutoff]
