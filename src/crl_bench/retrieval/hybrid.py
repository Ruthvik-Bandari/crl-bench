"""Hybrid retrieval: reciprocal rank fusion of BM25 and dense, optional cross-encoder rerank."""

from __future__ import annotations

from datetime import date
from typing import Protocol

from crl_bench.retrieval.base import ChunkStore, Hit, Retriever
from crl_bench.schemas import RetrievalConfig


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


def rrf(rankings: list[list[Hit]], rrf_k: int) -> list[tuple[str, float]]:
    """``sum 1/(rrf_k + rank)`` per chunk, best first, ties broken by chunk id."""
    fused: dict[str, float] = {}
    for hits in rankings:
        for h in hits:
            fused[h.chunk_id] = fused.get(h.chunk_id, 0.0) + 1.0 / (rrf_k + h.rank)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))


class HybridRetriever:
    name = "hybrid"

    def __init__(
        self,
        bm25: Retriever,
        dense: Retriever,
        cfg: RetrievalConfig,
        store: ChunkStore | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.bm25, self.dense = bm25, dense
        self.depth, self.rrf_k = cfg.hybrid.depth, cfg.hybrid.rrf_k
        self.rerank_depth = cfg.rerank.depth
        self.store = store
        self.reranker: Reranker | None = None
        if cfg.rerank.enabled:
            if store is None:
                raise ValueError("reranking needs the chunk store")
            if reranker is None:
                from crl_bench.retrieval.dense import CrossEncoderReranker  # lazy: needs extra

                reranker = CrossEncoderReranker(cfg)
            self.reranker = reranker

    def search(
        self, query: str, *, on: date, k: int, restrict_to: frozenset[str] | None = None
    ) -> list[Hit]:
        depth = max(self.depth, k)
        fused = rrf(
            [
                self.bm25.search(query, on=on, k=depth, restrict_to=restrict_to),
                self.dense.search(query, on=on, k=depth, restrict_to=restrict_to),
            ],
            self.rrf_k,
        )
        if self.reranker is not None and self.store is not None and fused:
            head, tail = fused[: self.rerank_depth], fused[self.rerank_depth :]
            position = {c: i for i, c in enumerate(self.store.chunk_ids)}
            texts = [self.store.texts[position[c]] for c, _ in head]
            rel = self.reranker.score(query, texts)
            order = sorted(range(len(head)), key=lambda i: (-rel[i], head[i][0]))
            fused = [(head[i][0], rel[i]) for i in order] + tail
        return [Hit(c, s, r) for r, (c, s) in enumerate(fused[:k], start=1)]
