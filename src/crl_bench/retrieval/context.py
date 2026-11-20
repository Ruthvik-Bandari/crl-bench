"""Condition contexts: the passages shown to the model in RETRIEVAL and ORACLE runs (D-005).

Both conditions get the same K, the same per-passage cap, the same seeded permutation (seed =
sha256 of the item id) and the same prompt, and both start from one deep search. RETRIEVAL is the
retriever's top-K. ORACLE (ruling R6) starts from that list and swaps in, for each uncovered gold
target (at most ``max_gold``), the best chunk *within* that target for the lowest-ranked non-gold
passage.
Passage text is the STORED chunk text; the query is the deficiency quote without page furniture
and redaction markers. Bundles are text-free.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any, Final

import numpy as np

from crl_bench.corpus.chunk import approx_tokens
from crl_bench.corpus.pit import PitContext, pit_status
from crl_bench.evaluation.quotes import furniture_ranges
from crl_bench.evaluation.score import counted_gold_references, targets_match
from crl_bench.extract.redaction import find_redactions
from crl_bench.hashing import canonical_json, sha256_text
from crl_bench.io import atomic_write_text
from crl_bench.retrieval.base import ChunkStore, Hit, Retriever
from crl_bench.retrieval.bm25 import Tokenizer
from crl_bench.schemas import (
    Condition,
    ContextBundle,
    CutTarget,
    GoldDeficiency,
    PassageRef,
    RetrievalConfig,
)

_REFERENCE_ID: Final = re.compile(r"Reference\s+ID:?\s*\d+", re.IGNORECASE)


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


_TOKENIZER: Final = Tokenizer()


def is_searchable(query: str) -> bool:
    """False when BM25 would tokenize the query to nothing (empty, punctuation or dashes only,
    zero-width characters, stopwords only). Dense and hybrid would still return passages for such
    a string, arbitrary ones, so every caller treats it as no query."""
    return bool(_TOKENIZER(query))


def _query_of(item_id: str, quote: str) -> str:
    """``build_query`` or a refusal: a quote with nothing searchable left after removing furniture
    and redactions (see ``is_searchable``) has no query, and searching one would return arbitrary
    passages. Refused like any other item that cannot get a real context (too few eligible hits,
    an undated letter), never a silent bundle."""
    query = build_query(quote)
    if not is_searchable(query):
        raise ContextError(
            f"{item_id}: the quote has no searchable text after removing furniture and redactions"
        )
    return query


_CONTEXT_SECTIONS: Final = ("chunking", "pit", "bm25", "dense", "hybrid", "rerank", "context")


def config_sha256(cfg: RetrievalConfig) -> str:
    """sha256 over the sections that change a context (not corpus build knobs, the M1 query seed
    or the embedding batch size)."""
    body = {name: getattr(cfg, name).model_dump(mode="json") for name in _CONTEXT_SECTIONS}
    body["dense"].pop("batch")
    return sha256_text(canonical_json(body))


def order_seed(item_id: str) -> str:
    return sha256_text(item_id)


def permutation(item_id: str, n: int) -> list[int]:
    """The presentation order: position ``j`` shows the ``perm[j]``-th item of the ordered list.
    Sorting by ``sha256(seed:i)`` is fully specified (no library RNG)."""
    seed = order_seed(item_id)
    return sorted(range(n), key=lambda i: sha256_text(f"{seed}:{i}"))


def gold_groups(gold: GoldDeficiency) -> list[list[str]]:
    """One group of corpus targets per resolved/ambiguous reference, in reference order (an
    ambiguous reference is ONE slot: any of its targets is enough), statutes dropped, groups
    de-duplicated."""
    out: list[list[str]] = []
    for _, group in counted_gold_references(gold):
        if group not in out:
            out.append(group)
    return out


def ordered_gold_targets(gold: GoldDeficiency) -> list[str]:
    """Every gold target in reference order, de-duplicated, without statutes."""
    return list(dict.fromkeys(t for g in gold_groups(gold) for t in g))


def _doc_matches(store: ChunkStore, chunk_id: str, targets: Sequence[str]) -> bool:
    """Decision 8: a chunk is gold when its document's target matches a gold target."""
    doc = store.docs[int(store.doc_of_chunk[store.position[chunk_id]])]
    return any(targets_match(dt, g) for dt in doc.target_ids for g in targets)


def chunks_of_target(store: ChunkStore, target: str) -> frozenset[str]:
    docs = [
        i for i, d in enumerate(store.docs) if any(targets_match(dt, target) for dt in d.target_ids)
    ]
    rows = np.flatnonzero(np.isin(store.doc_of_chunk, docs))
    return frozenset(store.chunk_ids[int(i)] for i in rows)


def _tokens(store: ChunkStore, chunk_ids: Sequence[str], cfg: RetrievalConfig) -> int:
    total = 0
    for c in chunk_ids:
        n = approx_tokens(len(store.texts[store.position[c]]))
        if n > cfg.chunking.max_approx_tokens:
            raise ContextError(f"{c}: passage exceeds {cfg.chunking.max_approx_tokens} tokens")
        total += n
    return total


def _check_inputs(store: ChunkStore, cfg: RetrievalConfig, corpus_version: str) -> None:
    if not corpus_version:
        raise ContextError("corpus_version is required")
    if store.pit != cfg.pit:
        raise ContextError("the chunk store's PIT settings differ from the config's")
    if store.corpus_version is not None and store.corpus_version != corpus_version:
        raise ContextError(
            f"the chunk store is corpus {store.corpus_version!r}, not {corpus_version!r}"
        )


def _bundle(
    item_id: str,
    condition: Condition,
    on: date,
    query: str,
    ordered: list[PassageRef],
    cfg: RetrievalConfig,
    corpus_version: str,
    store: ChunkStore,
    retriever: Retriever,
    **extra: Any,
) -> ContextBundle:
    """``ordered`` is in retriever-rank order; the same seeded permutation applies to both
    conditions, so identical sets give identical prompts."""
    ids = [p.chunk_id for p in ordered]
    if len(set(ids)) != len(ids):
        raise ContextError(f"{item_id}: duplicate passage in the context")
    perm = permutation(item_id, len(ordered))
    return ContextBundle(
        item_id=item_id,
        condition=condition,
        letter_date=on,
        query_sha256=sha256_text(query),
        passages=[ordered[i] for i in perm],
        order_seed=order_seed(item_id),
        corpus_version=corpus_version,
        chunk_manifest_sha256=store.chunk_manifest_sha256,
        retrieval_config_sha256=config_sha256(cfg),
        retriever=retriever.name,
        passage_tokens=_tokens(store, ids, cfg),
        **extra,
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


def _deep_search(
    retriever: Retriever, query: str, on: date, cfg: RetrievalConfig, item_id: str
) -> list[Hit]:
    """The one search both conditions start from: ``k + max_gold + 8`` deep. RETRIEVAL is its
    first ``k`` hits, and ORACLE starts from the same list (``hybrid.depth`` covers it, config
    validation). Fewer than ``k`` hits means the eligible pool is too small: refuse."""
    k = cfg.context.k
    deep = retriever.search(query, on=on, k=k + cfg.context.max_gold + 8)
    if len(deep) < k:
        raise ContextError(f"{item_id}: only {len(deep)} eligible hits, fewer than K={k}")
    return deep


def retrieval_context(
    item_id: str,
    quote: str,
    on: date,
    retriever: Retriever,
    store: ChunkStore,
    cfg: RetrievalConfig,
    *,
    corpus_version: str,
) -> ContextBundle:
    """The retriever's top-K eligible chunks in the seeded permutation."""
    _check_inputs(store, cfg, corpus_version)
    query = _query_of(item_id, quote)
    ctx = PitContext.from_corpus(store.docs, store.pit, on)
    hits = _deep_search(retriever, query, on, cfg, item_id)[: cfg.context.k]
    ordered = [_ref(store, ctx, h.chunk_id, h.rank, None) for h in hits]
    return _bundle(
        item_id, Condition.RETRIEVAL, on, query, ordered, cfg, corpus_version, store, retriever
    )


def oracle_context(
    item_id: str,
    quote: str,
    on: date,
    gold: GoldDeficiency,
    retriever: Retriever,
    store: ChunkStore,
    cfg: RetrievalConfig,
    *,
    corpus_version: str,
) -> ContextBundle:
    """Minimal-intervention oracle (ruling R6): RETRIEVAL's top-K, plus for each selected gold
    group that no passage covers (at most ``max_gold``; covered groups use no slot) its best chunk
    in place of the lowest-ranked non-gold passage. A gold-matching passage is never displaced."""
    _check_inputs(store, cfg, corpus_version)
    k = cfg.context.k
    query = _query_of(item_id, quote)
    ctx = PitContext.from_corpus(store.docs, store.pit, on)
    deep = _deep_search(retriever, query, on, cfg, item_id)
    all_targets = ordered_gold_targets(gold)
    slots: list[PassageRef] = [_ref(store, ctx, h.chunk_id, h.rank, None) for h in deep[:k]]
    held = {p.chunk_id for p in slots}
    inserted: list[str] = []
    displaced: list[str] = []
    cut: list[CutTarget] = []
    unavailable: list[str] = []
    used = 0
    for group in gold_groups(gold):
        label = " | ".join(group)
        if any(_doc_matches(store, c, group) for c in held):
            continue  # covered by a passage RETRIEVAL already shows: no slot used
        best = next(
            (h for h in deep if h.chunk_id not in held and _doc_matches(store, h.chunk_id, group)),
            None,
        )
        if best is None:
            restrict = frozenset().union(*(chunks_of_target(store, t) for t in group)) - held
            found = retriever.search(query, on=on, k=1, restrict_to=restrict) if restrict else []
            best = found[0] if found else None
            rank = None
        else:
            rank = best.rank
        if best is None:  # availability comes first: nothing to insert, whatever the budget
            unavailable.append(label)
            continue
        if used >= cfg.context.max_gold:
            cut.append(CutTarget(target=label, reason="beyond_max_gold"))
            continue
        victims = [
            i for i, p in enumerate(slots) if p.chunk_id not in inserted
            and not _doc_matches(store, p.chunk_id, all_targets)
        ]  # fmt: skip
        if not victims:
            cut.append(CutTarget(target=label, reason="nothing_to_displace"))
            continue
        v = max(victims)  # slots are in rank order: the last one is the lowest ranked
        displaced.append(slots[v].chunk_id)
        held.discard(slots[v].chunk_id)
        slots[v] = _ref(store, ctx, best.chunk_id, rank, True)
        held.add(best.chunk_id)
        inserted.append(best.chunk_id)
        used += 1
    ordered = [
        p.model_copy(update={"is_gold": _doc_matches(store, p.chunk_id, all_targets)})
        for p in slots
    ]
    return _bundle(
        item_id,
        Condition.ORACLE,
        on,
        query,
        ordered,
        cfg,
        corpus_version,
        store,
        retriever,
        gold_unavailable=unavailable,
        inserted_gold=inserted,
        displaced=displaced,
        cut_targets=cut,
    )


def write_contexts(path: Path, bundles: list[ContextBundle]) -> None:
    """Text-free JSONL, sorted by item id, atomic."""
    rows = sorted(bundles, key=lambda b: b.item_id)
    atomic_write_text(path, "".join(b.model_dump_json() + "\n" for b in rows))
