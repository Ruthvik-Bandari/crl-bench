"""BM25 over the index text, built at load (no artifact is persisted, nothing is unpickled).

Tokenizer (deterministic, in-house): NFKC, lowercase, regex ``\\d+(?:\\.\\d+)+[a-z]?`` (a CFR
section such as ``314.50``), ``[a-z]+\\d*[a-z\\d]*`` (words and codes such as ``q1a``) or
``\\d+``; the bm25s English stopwords are dropped and the PyStemmer English stemmer applied.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date

import bm25s
import numpy as np
import Stemmer
from bm25s.stopwords import STOPWORDS_EN

from crl_bench.retrieval.base import ChunkStore, Hit, rank_hits
from crl_bench.schemas import RetrievalConfig

_TOKEN = re.compile(r"\d+(?:\.\d+)+[a-z]?|[a-z]+\d*[a-z\d]*|\d+")
_STOP = frozenset(STOPWORDS_EN)


class Tokenizer:
    def __init__(self) -> None:
        self._stemmer = Stemmer.Stemmer("english")
        self._memo: dict[str, str] = {}

    def __call__(self, text: str) -> list[str]:
        words = _TOKEN.findall(unicodedata.normalize("NFKC", text).lower())
        out: list[str] = []
        for word in words:
            if word in _STOP:
                continue
            stem = self._memo.get(word)
            if stem is None:
                stem = self._memo[word] = self._stemmer.stemWord(word)
            out.append(stem)
        return out


class BM25Retriever:
    name = "bm25"

    def __init__(self, store: ChunkStore, cfg: RetrievalConfig) -> None:
        self.store = store
        self.tokenize = Tokenizer()
        self._index = bm25s.BM25(k1=cfg.bm25.k1, b=cfg.bm25.b)
        self._index.index([self.tokenize(t) for t in store.index_texts], show_progress=False)

    def scores(self, query: str) -> np.ndarray:
        tokens = self.tokenize(query)
        if not tokens:
            return np.zeros(len(self.store), dtype=np.float32)
        return np.asarray(self._index.get_scores(tokens), dtype=np.float32)

    def search(
        self, query: str, *, on: date, k: int, restrict_to: frozenset[str] | None = None
    ) -> list[Hit]:
        cand = self.store.candidates(on, restrict_to)
        scores = self.scores(query)
        cand = cand[scores[cand] > 0]  # a chunk sharing no query term is not a match
        return rank_hits(self.store, scores, cand, k)
