"""Shared, expensive-to-build fixtures built once per test session."""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pytest

from crl_bench.catalogs.fda_guidance import load_guidance_records
from crl_bench.references.resolve import (
    GUIDANCE_THRESHOLD,
    Catalogs,
    load_catalogs,
    normalize_title,
)
from crl_bench.retrieval import ChunkStore
from crl_bench.schemas import (
    Category,
    CharSpan,
    CitationStatus,
    GoldDeficiency,
    GoldLetter,
    GoldReference,
    GuidanceRecord,
)

REPO = Path(__file__).resolve().parent.parent
MANIFESTS = REPO / "data" / "manifests"

# real_quick_ratio = 2*min/(la+lb) >= threshold only when the longer title is at most this
# many times the shorter one, so the pair scan can stop early on length-sorted titles.
_LEN_FACTOR = 2 / GUIDANCE_THRESHOLD - 1

PAIRS_FILE = REPO / "tests" / "fixtures" / "guidance_sibling_pairs.json"

_PAIR_CACHE: dict[str, list[tuple[int, int]]] = {}  # guidance manifest sha256 -> pairs


@dataclass(frozen=True)
class CommittedGuidance:
    records: list[GuidanceRecord]
    # index pairs (i < j) of records whose normalized titles differ yet score >= the threshold
    sibling_pairs: list[tuple[int, int]]


def _sibling_pairs(records: list[GuidanceRecord]) -> list[tuple[int, int]]:
    norm = [normalize_title(r.title) for r in records]
    by_len: dict[int, list[int]] = {}
    for i, t in enumerate(norm):
        by_len.setdefault(len(t), []).append(i)
    matcher = SequenceMatcher(autojunk=False)
    pairs: list[tuple[int, int]] = []
    for i, a in enumerate(norm):
        matcher.set_seq2(a)  # seq2 statistics are cached across the inner loop
        span = range(int(len(a) / _LEN_FACTOR), int(len(a) * _LEN_FACTOR) + 2)
        for j in sorted(j for n in span for j in by_len.get(n, ()) if j > i):
            if norm[j] == a:
                continue  # draft/final twins: handled by the dated tie-break, not by siblings
            matcher.set_seq1(norm[j])
            if (
                matcher.real_quick_ratio() >= GUIDANCE_THRESHOLD
                and matcher.quick_ratio() >= GUIDANCE_THRESHOLD
                and matcher.ratio() >= GUIDANCE_THRESHOLD
            ):
                pairs.append((i, j))
    return pairs


def pairs_key() -> str:
    """Identifies the inputs of the pair scan: the guidance manifest, the normalizer, the cutoff."""
    meta = next(MANIFESTS.glob("catalog-fda-guidance-*.meta.json"))
    manifest_sha = str(json.loads(meta.read_text("utf-8"))["manifest_sha256"])
    return hashlib.sha256(
        f"{manifest_sha}|{inspect.getsource(normalize_title)}|{GUIDANCE_THRESHOLD}".encode()
    ).hexdigest()


def _committed_pairs(key: str) -> list[tuple[int, int]] | None:
    try:
        stored = json.loads(PAIRS_FILE.read_text("utf-8"))
    except (OSError, ValueError):
        return None
    if stored.get("key") != key:
        return None
    return [(int(a), int(b)) for a, b in stored["pairs"]]


@pytest.fixture(scope="session")
def committed_guidance(request: pytest.FixtureRequest) -> CommittedGuidance:
    """The committed guidance catalog and its sibling-title pairs, computed at most once.

    Cached on the guidance manifest sha256 (plus the title normalizer and the cutoff): in memory
    for the session, in the committed ``tests/fixtures/guidance_sibling_pairs.json`` and in
    pytest's cache. The scan itself takes several seconds, so it only runs when the catalog or
    the matching rules changed; ``python -m tests.conftest`` refreshes the committed file.
    """
    records = load_guidance_records(MANIFESTS)  # committed, offline
    key = pairs_key()
    if key not in _PAIR_CACHE:
        pairs = _committed_pairs(key)
        cache = getattr(request.config, "cache", None)  # absent under -p no:cacheprovider
        name = f"crl_bench/sibling_pairs/{key}"
        if pairs is None and cache is not None and (stored := cache.get(name, None)):
            pairs = [(int(a), int(b)) for a, b in stored]
        if pairs is None:
            pairs = _sibling_pairs(records)
            if cache is not None:
                cache.set(name, [list(p) for p in pairs])
        _PAIR_CACHE[key] = pairs
    return CommittedGuidance(records, _PAIR_CACHE[key])


def refresh_committed_pairs() -> None:
    pairs = _sibling_pairs(load_guidance_records(MANIFESTS))
    PAIRS_FILE.write_text(
        json.dumps({"key": pairs_key(), "pairs": [list(p) for p in pairs]}) + "\n", "utf-8"
    )


if __name__ == "__main__":
    refresh_committed_pairs()


@pytest.fixture(scope="session")
def real_catalogs() -> Catalogs:
    """Every committed catalog, loaded offline from ``data/manifests`` and ``data/catalogs``."""
    return load_catalogs(MANIFESTS, REPO / "data" / "catalogs")


BUNDLE_QUOTE = (
    "FDA may refuse to approve an NDA lacking adequate stability data for the drug product."
)


def make_gold(letter_id: str, *quotes: str) -> GoldLetter:
    """A gold letter with one 21 CFR 314.50-referencing deficiency per quote."""
    ref = GoldReference(
        text="21 CFR 314.50", source="named_in_letter", origin="annotator_added",
        status=CitationStatus.RESOLVED, targets=["21 CFR 314.50"],
    )  # fmt: skip
    defs = [
        GoldDeficiency(
            span=CharSpan(start=0, end=len(q)), quote=q, primary_category=Category.PRODUCT_QUALITY,
            unreadable=False, references=[ref],
        )
        for q in quotes
    ]  # fmt: skip
    return GoldLetter(letter_id=letter_id, text_sha256="a" * 64, annotator="A1", deficiencies=defs)


@pytest.fixture(scope="module")
def bundle_quote() -> str:
    """The deficiency quote ``store_and_bundle``'s bundle was built from."""
    return BUNDLE_QUOTE


@pytest.fixture(scope="module")
def store_and_bundle() -> tuple[ChunkStore, Any]:
    """A 31-document chunk store and the frozen RETRIEVAL bundle for ``bundle_quote``."""
    from datetime import date

    from crl_bench.corpus.chunk import ChunkWithText
    from crl_bench.evaluation.retrieval_eval import LetterMeta
    from crl_bench.hashing import sha256_text
    from crl_bench.retrieval import BM25Retriever
    from crl_bench.runs.contexts import build_bundles
    from crl_bench.runs.runner import gold_items
    from crl_bench.schemas import (
        Category,
        CharSpan,
        CitationStatus,
        Condition,
        CorpusDoc,
        GoldDeficiency,
        GoldLetter,
        GoldReference,
        RetrievalConfig,
    )

    sha = "a" * 64

    def doc(doc_id: str, **kw: Any) -> CorpusDoc:
        base: dict[str, Any] = {
            "doc_id": doc_id, "kind": "cfr", "source_id": "314.50", "version": "2020-01-01",
            "target_ids": ["21 CFR 314.50"], "title": "t", "url": "https://example.test/x",
            "source_sha256": sha, "valid_from": date(2000, 1, 1),
            "valid_from_source": "ecfr_version", "valid_to": None, "pages": None,
            "text_sha256": sha, "chunk_count": 1, "extractor": "test",
        }  # fmt: skip
        return CorpusDoc.model_validate({**base, **kw})

    def chunk(doc_id: str, text: str) -> ChunkWithText:
        return ChunkWithText.model_validate(
            {
                "chunk_id": f"{doc_id}#body#0", "doc_id": doc_id, "section_path": "body",
                "chunk_index": 0, "start": 0, "end": len(text),
                "approx_tokens": max(1, len(text) // 4), "text_sha256": sha256_text(text),
                "text": text,
            }
        )  # fmt: skip

    docs = [doc("cfr-314.50-v2020")]
    chunks = [chunk("cfr-314.50-v2020", "FDA may refuse to approve an NDA lacking adequate data")]
    for i in range(30):
        name = f"g-fill{i:02d}"
        docs.append(
            doc(name, kind="fda_guidance", source_id=name, target_ids=[name],
                valid_from=None, valid_from_source="catalog_issue_date")
        )  # fmt: skip
        chunks.append(chunk(name, f"stability approve data product t{i}"))
    cs = ChunkStore.from_rows(docs, chunks, RetrievalConfig().pit)
    ref = GoldReference(
        text="21 CFR 314.50", source="named_in_letter", origin="annotator_added",
        status=CitationStatus.RESOLVED, targets=["21 CFR 314.50"],
    )  # fmt: skip
    gold = GoldLetter(
        letter_id="L1", text_sha256=sha, annotator="A1",
        deficiencies=[
            GoldDeficiency(
                span=CharSpan(start=0, end=len(BUNDLE_QUOTE)), quote=BUNDLE_QUOTE,
                primary_category=Category.PRODUCT_QUALITY, unreadable=False, references=[ref],
            )
        ],
    )  # fmt: skip
    (bundle,) = build_bundles(
        gold_items([gold]), Condition.RETRIEVAL, golds=[gold], cfg=RetrievalConfig(), store=cs,
        retriever=BM25Retriever(cs, RetrievalConfig()), corpus_version="v1",
        letter_meta={"L1": LetterMeta(on=date(2022, 6, 1), family_id="f")},
    )  # fmt: skip
    return cs, bundle
