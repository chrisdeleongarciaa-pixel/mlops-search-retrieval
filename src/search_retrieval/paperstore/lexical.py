"""Small in-process BM25 for ranking the chunks of one paper, and the closed-book title matcher.

`read_chunks` ranks at most a few hundred chunks of a single paper, so an exhaustive scorer is
enough and keeps the reader free of an engine round trip. Ties keep chunk order.
"""

from collections import Counter
from math import log
import re
import unicodedata


TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())


def bm25(query: str, documents: list[str], *, k1: float = 1.2, b: float = 0.75) -> list[float]:
    terms = set(tokens(query))
    bags = [Counter(tokens(document)) for document in documents]
    if not terms or not bags:
        return [0.0] * len(documents)
    lengths = [sum(bag.values()) for bag in bags]
    average = sum(lengths) / len(lengths) or 1.0
    frequency = {term: sum(term in bag for bag in bags) for term in terms}
    scores = []
    for bag, length in zip(bags, lengths, strict=True):
        score = 0.0
        for term in terms:
            if tf := bag.get(term):
                idf = log(1 + (len(bags) - frequency[term] + 0.5) / (frequency[term] + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / average))
        scores.append(score)
    return scores


def normalized_title(title: str) -> str:
    """Case, accents, punctuation and spacing removed: the closed-book baseline's exact-match key."""
    decomposed = unicodedata.normalize("NFKD", title)
    plain = "".join(character for character in decomposed if not unicodedata.combining(character))
    return " ".join(tokens(plain))
