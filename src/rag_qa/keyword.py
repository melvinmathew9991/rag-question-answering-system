"""Keyword search (BM25) and reciprocal rank fusion, for hybrid search (Sprint 3).

Vector search matches meaning; BM25 matches the exact words of the question, which helps with
names, formulas and terms such as "Bernoulli" or "terminal velocity". Hybrid search merges the
two rankings with reciprocal rank fusion, which uses only ranks, so the two very different
score scales never have to be compared.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

STOPWORDS = frozenset("""
a an and are as at be been being by can do does did for from has have had how in into is it
its of on or so such than that the their them then there these they this those to was were
what when where which who whom why will with would you your
""".split())


def tokenize(text: str) -> list[str]:
    """Lower-case words and numbers, without stopwords or possessive 's; a final plural "s"
    is removed."""
    tokens = []
    for word in re.findall(r"[a-z0-9]+", re.sub(r"['\u2019]s\b", "", text.lower())):
        if word in STOPWORDS:
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        tokens.append(word)
    return tokens


class BM25Index:
    """Okapi BM25 over a fixed list of texts (k1 = 1.5, b = 0.75)."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        docs = [Counter(tokenize(text)) for text in texts]
        self.size = len(docs)
        self.lengths = np.array([sum(doc.values()) for doc in docs], dtype=np.float64)
        self.average = float(self.lengths.mean()) if self.size else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for row, doc in enumerate(docs):
            for term, count in doc.items():
                self.postings[term].append((row, count))

    def idf(self, term: str) -> float:
        df = len(self.postings.get(term, ()))
        return math.log((self.size - df + 0.5) / (df + 0.5) + 1.0)

    def scores(self, query: str) -> np.ndarray:
        """A BM25 score for every text; 0 where no query word occurs."""
        scores = np.zeros(self.size)
        if not self.size:
            return scores
        norm = self.k1 * (1 - self.b + self.b * self.lengths / (self.average or 1.0))
        for term in set(tokenize(query)):
            idf = self.idf(term)
            for row, count in self.postings.get(term, ()):
                scores[row] += idf * count * (self.k1 + 1) / (count + norm[row])
        return scores


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Merge rankings of ids: each id scores the sum of 1 / (k + rank) over the rankings.

    Ties keep the order in which ids first appear (the first ranking wins).
    """
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            fused[key] = fused.get(key, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda item: -item[1])   # sorted() is stable
