"""Condition contexts: the passages shown to the model in RETRIEVAL and ORACLE runs (D-005).

Both conditions get the same K, the same per-passage cap, the same seeded permutation (seed =
sha256 of the item id) and the same prompt. RETRIEVAL is the retriever's top-K. ORACLE swaps in,
for each gold target (at most ``max_gold``), the best chunk *within* that target, and fills the
rest with the highest-ranked non-gold chunks of the same retrieval run (hard negatives).
Passage text is the STORED chunk text; the query is the deficiency quote without page furniture
and redaction markers. Bundles are text-free.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Final

import numpy as np

from crl_bench.corpus.chunk import approx_tokens
from crl_bench.corpus.pit import PitContext, pit_status
from crl_bench.evaluation.quotes import furniture_ranges
from crl_bench.evaluation.score import targets_match
from crl_bench.extract.redaction import find_redactions
from crl_bench.hashing import sha256_text
from crl_bench.io import atomic_write_text
from crl_bench.retrieval.base import ChunkStore, Hit, Retriever
from crl_bench.schemas import (
    Condition,
    ContextBundle,
    GoldDeficiency,
    PassageRef,
    RetrievalConfig,
)

_REFERENCE_ID: Final = re.compile(r"Reference\s+ID:?\s*\d+", re.IGNORECASE)
_STATUTE_PREFIXES: Final = ("FD&C Act", "PHS Act")  # statutes are not in the corpus


class ContextError(ValueError):
    """A context cannot be built or does not match its quote."""


def build_query(quote: str) -> str:
    """The quote without page-furniture lines, FOIA redaction markers and inline
    ``Reference ID: N`` footers, whitespace collapsed. Pure and deterministic."""
    cut = sorted(
        [*furniture_ranges(quote), *((r.span.start, r.span.end) for r in find_redactions(quote))]
    )
    pieces: list[str] = []
    pos = 0
    for start, end in cut:
        if start > pos:
            pieces.append(quote[pos:start])
        pos = max(pos, end)
    pieces.append(quote[pos:])
    return " ".join(_REFERENCE_ID.sub(" ", " ".join(pieces)).split())


def config_sha256(cfg: RetrievalConfig) -> str:
    return sha256_text(cfg.model_dump_json())


def order_seed(item_id: str) -> str:
    return sha256_text(item_id)


def permutation(item_id: str, n: int) -> list[int]:
    """The presentation order: position ``j`` shows the ``perm[j]``-th item of the ordered list.
    Sorting by ``sha256(seed:i)`` is fully specified (no library RNG)."""
    seed = order_seed(item_id)
    return sorted(range(n), key=lambda i: sha256_text(f"{seed}:{i}"))


def ordered_gold_targets(gold: GoldDeficiency) -> list[str]:
    """Gold targets in reference order (de-duplicated), as ``score.gold_targets`` selects them,
    without statutes (which are not in the corpus)."""
    out: list[str] = []
    for ref in gold.references:
        if ref.status.value in ("resolved", "ambiguous"):
            out += [t for t in ref.targets if not t.startswith(_STATUTE_PREFIXES)]
    return list(dict.fromkeys(out))


def _doc_matches(store: ChunkStore, chunk_id: str, targets: list[str]) -> bool:
    """D-005/Decision 8: a chunk is gold when its document's target matches a gold target."""
    doc = store.docs[int(store.doc_of_chunk[store.position[chunk_id]])]
    return any(targets_match(dt, g) for dt in doc.target_ids for g in targets)


def chunks_of_target(store: ChunkStore, target: str) -> frozenset[str]:
    docs = [
        i for i, d in enumerate(store.docs) if any(targets_match(dt, target) for dt in d.target_ids)
    ]
    rows = np.flatnonzero(np.isin(store.doc_of_chunk, docs))
    return frozenset(store.chunk_ids[int(i)] for i in rows)


def _check_cap(store: ChunkStore, chunk_id: str, cfg: RetrievalConfig) -> None:
    chars = len(store.texts[store.position[chunk_id]])
    if approx_tokens(chars) > cfg.chunking.max_approx_tokens:
        raise ContextError(f"{chunk_id}: passage exceeds {cfg.chunking.max_approx_tokens} tokens")


def _bundle(
    item_id: str,
    condition: Condition,
    on: date,
    query: str,
    ordered: list[PassageRef],
    unavailable: list[str],
    cfg: RetrievalConfig,
    corpus_version: str,
    store: ChunkStore,
) -> ContextBundle:
    for p in ordered:
        _check_cap(store, p.chunk_id, cfg)
    perm = permutation(item_id, len(ordered))
    return ContextBundle(
        item_id=item_id,
        condition=condition,
        letter_date=on,
        query_sha256=sha256_text(query),
        passages=[ordered[i] for i in perm],
        order_seed=order_seed(item_id),
        corpus_version=corpus_version,
        retrieval_config_sha256=config_sha256(cfg),
        gold_unavailable=unavailable,
    )


def _ref(
    store: ChunkStore, ctx: PitContext, chunk_id: str, rank: int | None, is_gold: bool | None
) -> PassageRef:
    doc = store.docs[int(store.doc_of_chunk[store.position[chunk_id]])]
    st = pit_status(doc, ctx)
    return PassageRef(
        chunk_id=chunk_id,
        is_gold=is_gold,
        retriever_rank=rank,
        anachronistic=st.anachronistic,
        clamped=st.clamped,
    )


def retrieval_context(
    item_id: str,
    quote: str,
    on: date,
    retriever: Retriever,
    store: ChunkStore,
    cfg: RetrievalConfig,
    *,
    corpus_version: str = "v1",
) -> ContextBundle:
    """The retriever's top-K eligible chunks in the seeded permutation."""
    query = build_query(quote)
    ctx = PitContext.from_corpus(store.docs, store.pit, on)
    hits = retriever.search(query, on=on, k=cfg.context.k)
    ordered = [_ref(store, ctx, h.chunk_id, h.rank, None) for h in hits]
    return _bundle(item_id, Condition.RETRIEVAL, on, query, ordered, [], cfg, corpus_version, store)


def oracle_context(
    item_id: str,
    quote: str,
    on: date,
    gold: GoldDeficiency,
    retriever: Retriever,
    store: ChunkStore,
    cfg: RetrievalConfig,
    *,
    corpus_version: str = "v1",
) -> ContextBundle:
    """Gold chunks (best eligible chunk within each gold target) plus hard-negative distractors,
    K passages in all; a gold target with no eligible chunk is listed and replaced by a
    distractor."""
    k = cfg.context.k
    query = build_query(quote)
    ctx = PitContext.from_corpus(store.docs, store.pit, on)
    all_targets = ordered_gold_targets(gold)
    targets = all_targets[: cfg.context.max_gold]
    deep = retriever.search(query, on=on, k=k + cfg.context.max_gold + 8)
    rank_of: dict[str, int] = {h.chunk_id: h.rank for h in deep}
    gold_ids: list[str] = []
    unavailable: list[str] = []
    for target in targets:
        if any(_doc_matches(store, c, [target]) for c in gold_ids):
            continue  # an already chosen gold chunk covers this target
        restrict = chunks_of_target(store, target) - set(gold_ids)
        hit: list[Hit] = (
            retriever.search(query, on=on, k=1, restrict_to=restrict) if restrict else []
        )
        if hit:
            gold_ids.append(hit[0].chunk_id)
        else:
            unavailable.append(target)
    ordered = [_ref(store, ctx, c, rank_of.get(c), True) for c in gold_ids]
    for h in deep:
        if len(ordered) >= k:
            break
        if h.chunk_id in gold_ids or _doc_matches(store, h.chunk_id, all_targets):
            continue
        ordered.append(_ref(store, ctx, h.chunk_id, h.rank, False))
    return _bundle(
        item_id, Condition.ORACLE, on, query, ordered, unavailable, cfg, corpus_version, store
    )


def write_contexts(path: Path, bundles: list[ContextBundle]) -> None:
    """Text-free JSONL, sorted by item id, atomic."""
    rows = sorted(bundles, key=lambda b: b.item_id)
    atomic_write_text(path, "".join(b.model_dump_json() + "\n" for b in rows))
