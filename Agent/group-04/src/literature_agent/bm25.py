from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable

TOKEN_RE = re.compile(r"[a-z0-9]+", re.I)


def tokenize(text: str) -> list[str]: return TOKEN_RE.findall(text.lower())


@dataclass
class BM25Index:
    ids: list[str]; docs: list[list[str]]; k1: float = 1.5; b: float = 0.75

    def __post_init__(self):
        self.tf = [Counter(d) for d in self.docs]; self.lengths = [len(d) for d in self.docs]
        self.avgdl = sum(self.lengths) / max(1, len(self.lengths)); df = defaultdict(int)
        self.postings = defaultdict(list)
        for i, counts in enumerate(self.tf):
            for t, frequency in counts.items():
                df[t] += 1; self.postings[t].append((i, frequency))
        n = len(self.docs); self.idf = {t: math.log(1 + (n - f + .5) / (f + .5)) for t, f in df.items()}

    @classmethod
    def build(cls, rows: Iterable[tuple[str, str]], k1=1.5, b=.75):
        pairs = [(str(i), tokenize(t)) for i, t in rows]
        return cls([x[0] for x in pairs], [x[1] for x in pairs], k1, b)

    def search(self, query: str, k: int = 50) -> list[tuple[str, float]]:
        scores = defaultdict(float)
        # Repeated query terms retain the original implementation's qtf behavior.
        for term in tokenize(query):
            idf = self.idf.get(term, 0)
            for i, f in self.postings.get(term, ()):
                dl = self.lengths[i]
                scores[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1)))
        ranked = sorted(((self.ids[i], score) for i, score in scores.items()), key=lambda x: (-x[1], x[0]))
        if len(ranked) < k:
            used = {x[0] for x in ranked}
            ranked.extend((pid, 0.0) for pid in sorted(self.ids) if pid not in used)
        return ranked[:k]
