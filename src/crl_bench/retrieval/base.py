"""Retriever protocol, the verified chunk store and the shared ranking rules.

Every retriever ranks only chunks that are eligible on the query date (a PRE-filter, never a
post-filter) and that are not exact-text duplicates of a lower chunk id (M5), so the top-k
always holds k eligible, distinct passages. Ties are broken by chunk id.
"""

from __future__ import annotations

import gzip
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import NamedTuple, Protocol

import numpy as np
import numpy.typing as npt
from pydantic import ValidationError

from crl_bench.corpus.build import CorpusBuildError, corpus_paths
from crl_bench.corpus.chunk import ChunkWithText, cfr_heading, index_context, index_text
from crl_bench.corpus.pit import PitContext, eligible_mask
from crl_bench.hashing import sha256_bytes, sha256_text
from crl_bench.schemas import Chunk, CorpusDoc, CorpusMeta, PitSection


class RetrievalError(RuntimeError):
    """The chunk store or an index is missing, unverifiable or inconsistent."""


class Hit(NamedTuple):
    chunk_id: str
    score: float
    rank: int  # 1-based


class Retriever(Protocol):
    name: str

    def search(
        self, query: str, *, on: date, k: int, restrict_to: frozenset[str] | None = None
    ) -> list[Hit]: ...


class Encoder(Protocol):
    model_id: str
    revision: str
    dim: int

    def encode(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        """float32 rows, L2-normalized."""
        ...


@dataclass(frozen=True, init=False)
class ChunkStore:
    """The indexable chunks (sorted by chunk id) with their index text and their documents.

    Built only by ``load`` (verified against the committed manifests) or ``from_rows``.
    """

    chunk_ids: tuple[str, ...]
    texts: tuple[str, ...]  # original chunk text (what a prompt would show)
    index_texts: tuple[str, ...]  # ``index_text`` view (what is indexed and embedded)
    docs: tuple[CorpusDoc, ...]  # every corpus document, eligibility and history come from all
    doc_of_chunk: npt.NDArray[np.intp]  # index into ``docs`` per chunk
    text_group: npt.NDArray[np.intp]  # equal for identical index text citing the same targets
    position: Mapping[str, int]  # chunk id -> row
    pit: PitSection
    chunk_manifest_sha256: str | None
    corpus_version: str | None  # the label the store was loaded under; None: synthetic

    @classmethod
    def from_rows(
        cls,
        docs: Sequence[CorpusDoc],
        chunks: Sequence[ChunkWithText],
        pit: PitSection = PitSection(),  # noqa: B008 - frozen model
        chunk_manifest_sha256: str | None = None,
        corpus_version: str | None = None,
    ) -> ChunkStore:
        by_doc = {d.doc_id: i for i, d in enumerate(docs)}
        rows = sorted((c for c in chunks if c.indexable), key=lambda c: c.chunk_id)
        unknown = [c.chunk_id for c in rows if c.doc_id not in by_doc]
        if unknown:
            raise RetrievalError(f"chunks of unknown documents: {unknown[:3]}")
        headings = {  # the eCFR section name: the first line of each section's first chunk
            c.doc_id: cfr_heading(c.text)
            for c in chunks
            if c.start == 0 and c.doc_id in by_doc and docs[by_doc[c.doc_id]].kind == "cfr"
        }
        views = tuple(
            index_text(
                c.text,
                line_numbered=docs[by_doc[c.doc_id]].line_numbered,
                context=index_context(
                    docs[by_doc[c.doc_id]], c.cfr_paragraph, headings.get(c.doc_id, "")
                ),
            )
            for c in rows
        )
        # M5 + I2: identical text collapses only when the documents cite the same target(s)
        groups: dict[tuple[tuple[str, ...], str], int] = {}
        group = [
            groups.setdefault(
                (tuple(sorted(docs[by_doc[c.doc_id]].target_ids)), sha256_text(v)), len(groups)
            )
            for c, v in zip(rows, views, strict=True)
        ]
        store = object.__new__(cls)
        for name, value in (
            ("chunk_ids", tuple(c.chunk_id for c in rows)),
            ("texts", tuple(c.text for c in rows)),
            ("index_texts", views),
            ("docs", tuple(docs)),
            ("doc_of_chunk", np.asarray([by_doc[c.doc_id] for c in rows], dtype=np.intp)),
            ("text_group", np.asarray(group, dtype=np.intp)),
            ("position", {c.chunk_id: i for i, c in enumerate(rows)}),
            ("pit", pit),
            ("chunk_manifest_sha256", chunk_manifest_sha256),
            ("corpus_version", corpus_version),
        ):
            object.__setattr__(store, name, value)
        return store

    @classmethod
    def load(
        cls,
        corpus_dir: Path,
        manifest_dir: Path,
        version: str = "v1",
        pit: PitSection = PitSection(),  # noqa: B008 - frozen model
    ) -> ChunkStore:
        """The local chunk text, verified against the committed docs and chunk manifests."""
        docs_path, chunks_path, meta_path = corpus_paths(manifest_dir, version)
        try:
            meta = CorpusMeta.model_validate_json(meta_path.read_text("utf-8"))
            docs_bytes = docs_path.read_bytes()
            chunks_bytes = gzip.decompress(chunks_path.read_bytes())
            docs = [
                CorpusDoc.model_validate_json(x) for x in docs_bytes.decode("utf-8").splitlines()
            ]
            manifest = {
                c.chunk_id: c
                for c in (
                    Chunk.model_validate_json(x) for x in chunks_bytes.decode("utf-8").splitlines()
                )
            }
            local = (corpus_dir / version / "chunks.jsonl").read_text("utf-8")
            rows = [ChunkWithText.model_validate_json(x) for x in local.splitlines()]
        except (OSError, ValidationError, EOFError) as exc:
            raise CorpusBuildError(
                f"corpus {version}: manifests or local text missing or unreadable ({exc}); "
                "run `crl-bench corpus build`"
            ) from exc
        if sha256_bytes(docs_bytes) != meta.docs_manifest_sha256:
            raise CorpusBuildError(f"{docs_path.name} does not match {meta_path.name}")
        if sha256_bytes(chunks_bytes) != meta.chunks_manifest_sha256:
            raise CorpusBuildError(f"{chunks_path.name} does not match {meta_path.name}")
        seen = set()
        for row in rows:
            want = manifest.get(row.chunk_id)
            if (
                want is None
                or want.text_sha256 != sha256_text(row.text)
                or (want.indexable, want.skip_reason) != (row.indexable, row.skip_reason)
            ):
                raise CorpusBuildError(
                    f"{row.chunk_id}: local chunk differs from the committed manifest"
                )
            seen.add(row.chunk_id)
        if seen != manifest.keys():
            raise CorpusBuildError("local chunks and the committed manifest list different ids")
        return cls.from_rows(docs, rows, pit, meta.chunks_manifest_sha256, version)

    def __len__(self) -> int:
        return len(self.chunk_ids)

    def eligible(self, on: date, strict_guidance: bool | None = None) -> npt.NDArray[np.bool_]:
        """PIT mask over the chunks: computed over the FULL corpus (``PitContext``)."""
        ctx = PitContext.from_corpus(self.docs, self.pit, on, strict_guidance)
        return eligible_mask(self.doc_of_chunk.tolist(), self.docs, ctx)

    def candidates(
        self, on: date, restrict_to: frozenset[str] | None = None
    ) -> npt.NDArray[np.intp]:
        """Ascending indexes (= chunk-id order) a query may rank on ``on``.

        Eligible chunks only; identical index text collapses to its lowest chunk id (M5).
        """
        mask = self.eligible(on)
        if restrict_to is not None:
            allowed = np.zeros(len(self), dtype=np.bool_)
            allowed[[self.position[c] for c in restrict_to if c in self.position]] = True
            mask &= allowed
        idx = np.flatnonzero(mask)
        _, first = np.unique(self.text_group[idx], return_index=True)
        return idx[np.sort(first)]


def rank_hits(
    store: ChunkStore, scores: npt.NDArray[np.floating], cand: npt.NDArray[np.intp], k: int
) -> list[Hit]:
    """Top ``k`` of ``cand`` by descending score; ties go to the lower chunk id (stable sort)."""
    if k < 1 or not cand.size:
        return []
    order = np.argsort(-scores[cand], kind="stable")[:k]
    return [
        Hit(store.chunk_ids[int(cand[o])], float(scores[cand[o]]), r)
        for r, o in enumerate(order, start=1)
    ]
