"""Build the retrieval corpus offline from ``data/raw`` and verify a rebuild.

The only input list is the frozen ``corpus-sources-<version>.jsonl``: every ``ok`` row is read
from disk, its sha256 checked against the pin, turned into normalized text and chunked. The
build never touches the network or an OCR engine.

Committed, text-free: ``corpus-<v>.docs.jsonl``, ``corpus-<v>.chunks.jsonl`` and
``corpus-<v>.meta.json`` (frozen through ``write_snapshot``; a drifting rebuild refuses).
Git-ignored, under ``corpus_dir/<v>/``: ``docs/<doc_id>.json`` (text and spans) and
``chunks.jsonl`` (each chunk with its text). ``verify_corpus`` re-hashes those local files
against the committed manifests, which is how a collaborator proves an identical rebuild.
"""

from __future__ import annotations

import gzip
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from crl_bench.catalogs.ecfr import parse_section
from crl_bench.corpus.chunk import (
    CHUNKER_VERSION,
    ChunkWithText,
    boilerplate_key,
    chunk_document_ex,
)
from crl_bench.corpus.fetch import SourceRow, SourcesMeta, source_file, sources_paths
from crl_bench.corpus.ocr import OcrStore
from crl_bench.corpus.text import (
    DocText,
    TextExtractionError,
    cfr_document_text,
    doc_from_pages,
    document_text,
    ich_step4_date,
)
from crl_bench.hashing import sha256_bytes, sha256_text
from crl_bench.ingest.snapshot import SnapshotError, guard_frozen, to_jsonl
from crl_bench.io import atomic_write_bytes, atomic_write_text, gzip_canonical
from crl_bench.schemas import (
    Chunk,
    ChunkingSection,
    CorpusDoc,
    CorpusKind,
    CorpusMeta,
    CorpusProfile,
    ValidFromSource,
)

EXTRACTOR_PDF = "pypdfium2-textlayer-1"
EXTRACTOR_CFR = "ecfr-xml-1"
EXTRACTOR_NONE = "none-removed"
EXTRACTOR_OCR = "pypdfium2-ocr-1"
BOILERPLATE_DOCS = 5  # a passage repeated in this many document families is boilerplate
EMPTY_SHA = sha256_bytes(b"")
_VALID_FROM_SOURCE: dict[str, ValidFromSource] = {
    "cfr": "ecfr_version",
    "ich": "ich_dates_yaml",
    "fda_guidance": "catalog_issue_date",
}


class CorpusBuildError(RuntimeError):
    """A source is missing, drifted from its pinned sha, or the build is inconsistent."""


class StoredDoc(DocText):
    """The local (git-ignored) ``docs/<doc_id>.json``: a document's text and spans."""

    doc_id: str


@dataclass(slots=True)
class BuildStats:
    docs_by_kind: Counter[str] = field(default_factory=Counter)
    chunks_by_kind: Counter[str] = field(default_factory=Counter)
    tokens_by_kind: dict[str, list[int]] = field(default_factory=dict)
    low_text_docs: dict[str, list[int]] = field(default_factory=dict)  # doc_id -> low pages
    no_text: dict[str, str] = field(default_factory=dict)  # doc_id -> reason
    removed: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    below_min_chunks: int = 0
    ich_date_check: Counter[str] = field(default_factory=Counter)  # yaml vs page-1 line
    pages: int = 0
    ocr_pages: int = 0
    ocr_recovered: list[str] = field(default_factory=list)  # empty text layer, OCR found text
    toc_regions: int = 0
    toc_chars: int = 0
    skip_reasons: Counter[str] = field(default_factory=Counter)


@dataclass(frozen=True, slots=True)
class BuildResult:
    meta: CorpusMeta
    stats: BuildStats
    docs_path: Path
    chunks_path: Path
    meta_path: Path


def corpus_paths(manifest_dir: Path, version: str) -> tuple[Path, Path, Path]:
    stem = f"corpus-{version}"
    return (
        manifest_dir / f"{stem}.docs.jsonl",
        manifest_dir / f"{stem}.chunks.jsonl.gz",
        manifest_dir / f"{stem}.meta.json",
    )


def load_sources(manifest_dir: Path, version: str) -> tuple[list[SourceRow], SourcesMeta]:
    """The frozen sources manifest, checked against its meta."""
    manifest, meta_path = sources_paths(manifest_dir, version)
    try:
        meta = SourcesMeta.model_validate_json(meta_path.read_text("utf-8"))
        data = manifest.read_bytes()
    except (OSError, ValidationError) as exc:
        raise CorpusBuildError(
            f"{manifest}: no frozen sources; run `crl-bench corpus fetch`"
        ) from exc
    if sha256_bytes(data) != meta.manifest_sha256:
        raise CorpusBuildError(f"{manifest.name} does not match its meta")
    rows = [SourceRow.model_validate_json(x) for x in data.decode("utf-8").splitlines()]
    return sorted(rows, key=lambda r: r.doc_id), meta


def _doc_text(
    row: SourceRow, data: bytes, ocr: OcrStore | None
) -> tuple[DocText, str | None, bool]:
    """Text of one source, why none came out (if so), and whether committed OCR text was used."""
    if row.kind == "cfr":
        section = parse_section(section_xml=data, as_of=date.fromisoformat(row.version))
        return cfr_document_text(section), None, False  # a reserved section keeps its heading
    try:
        doc = document_text(data)
    except TextExtractionError as exc:
        return DocText(text=""), f"pdf_error: {exc}", False
    if doc.text.strip():
        return doc, None, False
    pages = ocr.pages(row.sha256 or "") if ocr is not None else None
    if pages is not None:
        scanned = doc_from_pages(pages)
        if scanned.text.strip():
            return scanned, None, True
        return doc, "empty text layer and the committed OCR text is empty", False
    return doc, "empty text layer (scanned) and no committed OCR text; run corpus ocr", False


def _corpus_doc(
    row: SourceRow,
    title: str,
    doc: DocText,
    chunk_count: int,
    extractor: str,
    line_numbered: bool = False,
) -> CorpusDoc:
    kind: CorpusKind = row.kind
    removed = row.status == "removed"
    targets = {"cfr": f"21 CFR {row.source_id}"}.get(kind, row.source_id)
    return CorpusDoc(
        doc_id=row.doc_id,
        kind=kind,
        source_id=row.source_id,
        version=row.version,
        target_ids=[targets],
        title=title,
        url=row.url or "",
        source_sha256=EMPTY_SHA if removed else row.sha256 or EMPTY_SHA,
        valid_from=(
            date.fromisoformat(row.version)
            if kind == "cfr"
            else row.valid_from
            if kind == "ich"
            else None
        ),
        valid_from_source=_VALID_FROM_SOURCE[kind],
        valid_to=row.valid_to if kind != "fda_guidance" else None,
        pages=len(doc.page_spans) or None,
        text_sha256=sha256_text(doc.text),
        chunk_count=chunk_count,
        extractor=EXTRACTOR_NONE if removed else extractor,
        line_numbered=line_numbered,
    )


def build_corpus(
    rows: Sequence[SourceRow],
    titles: Mapping[str, str],
    raw_dir: Path,
    manifest_dir: Path,
    corpus_dir: Path,
    chunking: ChunkingSection,
    *,
    version: str = "v1",
    profile: CorpusProfile = "full",
    config_sha256: str,
    inputs_sha256: Mapping[str, str],
    ocr: OcrStore | None = None,
    progress: Callable[[str], None] | None = None,
) -> BuildResult:
    """Build every ``ok`` source into docs and chunks, then freeze (or verify) the manifests."""
    docs_path, chunks_path, meta_path = corpus_paths(manifest_dir, version)
    previous = _read_meta(meta_path)
    out_dir = corpus_dir / version
    stats = BuildStats()
    docs: list[CorpusDoc] = []
    entries: list[tuple[Chunk, str, str]] = []  # (chunk, text, kind)
    info: dict[str, tuple[str, bool]] = {}  # doc_id -> (family, line_numbered)
    for n, row in enumerate(sorted(rows, key=lambda r: r.doc_id), 1):
        if row.status == "missing":
            stats.missing.append(f"{row.doc_id}: {row.detail or ''}")
            continue
        title = titles.get(row.doc_id, f"21 CFR {row.source_id}" if row.kind == "cfr" else "")
        if row.status == "removed":
            stats.removed.append(row.doc_id)
            docs.append(_corpus_doc(row, title, DocText(text=""), 0, EXTRACTOR_NONE))
            stats.docs_by_kind[row.kind] += 1
            continue
        path = source_file(raw_dir, row.kind, row.source_id, row.doc_id, row.version, row.url)
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise CorpusBuildError(f"{row.doc_id}: cannot read {path}: {exc}") from exc
        if sha256_bytes(data) != row.sha256:
            raise CorpusBuildError(f"{row.doc_id}: {path} no longer matches its pinned sha256")
        doc, why, ocred = _doc_text(row, data, ocr)
        result = chunk_document_ex(row.doc_id, doc, row.kind, chunking)
        extractor = EXTRACTOR_CFR if row.kind == "cfr" else EXTRACTOR_PDF
        if ocred and ocr is not None:
            extractor = f"{EXTRACTOR_OCR}+{ocr.meta.engine}"
            stats.ocr_recovered.append(row.doc_id)
            stats.ocr_pages += len(doc.page_spans)
        if why is not None:
            stats.no_text[row.doc_id] = why
        if doc.low_text_pages:
            stats.low_text_docs[row.doc_id] = doc.low_text_pages
        stats.pages += len(doc.page_spans)
        stats.toc_regions += result.toc_regions
        stats.toc_chars += result.toc_chars
        if row.kind == "ich" and row.valid_from is not None and doc.page_spans:
            page1 = doc.text[doc.page_spans[0].start : doc.page_spans[0].end]
            found = ich_step4_date(page1)
            stats.ich_date_check[
                "page1_agrees"
                if found == row.valid_from
                else "page1_absent"
                if found is None
                else "page1_differs"
            ] += 1
        entries += [(c, t, row.kind) for c, t in result.chunks]
        stats.docs_by_kind[row.kind] += 1
        docs.append(
            _corpus_doc(row, title, doc, len(result.chunks), extractor, result.line_numbered)
        )
        info[row.doc_id] = (_family(row), result.line_numbered)
        atomic_write_text(
            out_dir / "docs" / f"{row.doc_id}.json",
            StoredDoc(doc_id=row.doc_id, **doc.model_dump()).model_dump_json() + "\n",
        )
        if progress and n % 100 == 0:
            progress(f"{n}/{len(rows)} documents, {len(entries)} chunks")

    entries = _mark_boilerplate(entries, info)
    ids = [c.chunk_id for c, _, _ in entries]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise CorpusBuildError(f"chunk id collision across the corpus: {dup[:3]}")
    chunks = [c for c, _, _ in entries]
    for chunk, _, kind in entries:
        stats.chunks_by_kind[kind] += 1
        stats.tokens_by_kind.setdefault(kind, []).append(chunk.approx_tokens)
        stats.below_min_chunks += chunk.approx_tokens < chunking.min_approx_tokens
        stats.skip_reasons[chunk.skip_reason or "indexable"] += 1
    local_lines = [ChunkWithText(**c.model_dump(), text=t).model_dump_json() for c, t, _ in entries]

    docs_text = to_jsonl(docs)
    chunks_text = "".join(c.model_dump_json(exclude_none=True) + "\n" for c in chunks)
    docs_sha, chunks_sha = sha256_text(docs_text), sha256_text(chunks_text)
    meta = CorpusMeta(
        version=version,
        profile=profile,
        inputs_sha256=dict(sorted(inputs_sha256.items())),
        config_sha256=config_sha256,
        chunker_version=CHUNKER_VERSION,
        doc_count=len(docs),
        chunk_count=len(chunks),
        counts_by_kind=dict(sorted(stats.docs_by_kind.items())),  # type: ignore[arg-type]
        missing=sorted(stats.missing),
        docs_manifest_sha256=docs_sha,
        chunks_manifest_sha256=chunks_sha,
    )
    guard_frozen(previous.docs_manifest_sha256 if previous else None, docs_sha, meta_path, "docs")
    guard_frozen(
        previous.chunks_manifest_sha256 if previous else None, chunks_sha, meta_path, "chunks"
    )
    atomic_write_text(out_dir / "chunks.jsonl", "".join(x + "\n" for x in local_lines))
    atomic_write_text(docs_path, docs_text)
    atomic_write_bytes(chunks_path, gzip_canonical(chunks_text.encode("utf-8")))
    atomic_write_text(meta_path, meta.model_dump_json(indent=2) + "\n")
    return BuildResult(meta, stats, docs_path, chunks_path, meta_path)


def chunking_sha256(cfg: ChunkingSection) -> str:
    """The config pin: sha256 of the canonical JSON of the ``chunking`` section only."""
    return sha256_text(json.dumps(cfg.model_dump(), sort_keys=True, separators=(",", ":")))


def _family(row: SourceRow) -> str:
    """The document family: a CFR section, an ICH guideline (all revisions), or a guidance."""
    if row.kind == "ich":
        return f"ich:{row.source_id.split('(')[0]}"
    return f"{row.kind}:{row.source_id}"


def _mark_boilerplate(
    entries: list[tuple[Chunk, str, str]], info: Mapping[str, tuple[str, bool]]
) -> list[tuple[Chunk, str, str]]:
    """Mark text repeated across ``BOILERPLATE_DOCS`` or more document families.

    Versions of one eCFR section (or revisions of one ICH guideline) repeat their text by
    construction, so families are counted, not documents, and eCFR is never boilerplate.
    """
    families: dict[str, set[str]] = {}
    keys = [
        boilerplate_key(t, line_numbered=info[c.doc_id][1]) if c.indexable and kind != "cfr" else ""
        for c, t, kind in entries
    ]
    for (c, _, _), key in zip(entries, keys, strict=True):
        if key:
            families.setdefault(key, set()).add(info[c.doc_id][0])
    return [
        (c.model_copy(update={"indexable": False, "skip_reason": "boilerplate"}), t, k)
        if key and len(families[key]) >= BOILERPLATE_DOCS
        else (c, t, k)
        for (c, t, k), key in zip(entries, keys, strict=True)
    ]


def _read_meta(path: Path) -> CorpusMeta | None:
    if not path.is_file():
        return None
    try:
        return CorpusMeta.model_validate_json(path.read_text("utf-8"))
    except (OSError, ValidationError) as exc:
        raise SnapshotError(f"{path.name} is unreadable: {exc}") from exc


@dataclass(frozen=True, slots=True)
class VerifyResult:
    docs_checked: int
    chunks_checked: int
    mismatches: list[str]


def verify_corpus(manifest_dir: Path, corpus_dir: Path, version: str = "v1") -> VerifyResult:
    """Re-hash the local corpus against the committed manifests; every difference is listed."""
    docs_path, chunks_path, meta_path = corpus_paths(manifest_dir, version)
    meta = _read_meta(meta_path)
    if meta is None:
        raise CorpusBuildError(f"{meta_path.name} not found; nothing to verify against")
    bad: list[str] = []
    docs_bytes = docs_path.read_bytes()
    chunks_bytes = gzip.decompress(chunks_path.read_bytes())  # the pin is on the plain bytes
    for name, data, want in (
        (docs_path.name, docs_bytes, meta.docs_manifest_sha256),
        (chunks_path.name, chunks_bytes, meta.chunks_manifest_sha256),
    ):
        if sha256_bytes(data) != want:
            bad.append(f"{name}: does not match {meta_path.name}")
    docs = [CorpusDoc.model_validate_json(x) for x in docs_bytes.decode("utf-8").splitlines()]
    want_chunks = {
        c.chunk_id: c
        for c in (Chunk.model_validate_json(x) for x in chunks_bytes.decode("utf-8").splitlines())
    }
    local = corpus_dir / version
    texts: dict[str, str] = {}
    for d in docs:
        path = local / "docs" / f"{d.doc_id}.json"
        if d.extractor == EXTRACTOR_NONE:  # a removed eCFR version has no text
            continue
        try:
            stored = StoredDoc.model_validate_json(path.read_text("utf-8"))
        except (OSError, ValidationError):
            bad.append(f"{d.doc_id}: local document text missing or unreadable")
            continue
        if sha256_text(stored.text) != d.text_sha256:
            bad.append(f"{d.doc_id}: local text sha256 differs from the manifest")
        texts[d.doc_id] = stored.text
    seen: set[str] = set()
    chunks_file = local / "chunks.jsonl"
    try:
        lines = chunks_file.read_text("utf-8").splitlines()
    except OSError:
        return VerifyResult(len(docs), 0, [*bad, f"{chunks_file}: missing"])
    for line in lines:
        row = ChunkWithText.model_validate_json(line)
        seen.add(row.chunk_id)
        expected = want_chunks.get(row.chunk_id)
        if expected is None:
            bad.append(f"{row.chunk_id}: not in the committed manifest")
        elif (row.indexable, row.skip_reason) != (expected.indexable, expected.skip_reason):
            bad.append(f"{row.chunk_id}: local indexable flags differ from the manifest")
        elif sha256_text(row.text) != expected.text_sha256:
            bad.append(f"{row.chunk_id}: local text sha256 differs from the manifest")
        elif (doc := texts.get(row.doc_id)) is not None and doc[
            expected.start : expected.end
        ] != row.text:
            bad.append(f"{row.chunk_id}: offsets do not slice the document text to the chunk")
    bad += [f"{cid}: in the manifest but not local" for cid in sorted(want_chunks.keys() - seen)]
    return VerifyResult(len(docs), len(seen), bad)


def distribution(values: Sequence[int]) -> dict[str, float]:
    """Mean, median, p95 and max of ``values`` (nearest-rank percentile)."""
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, -(-95 * len(ordered) // 100) - 1))
    return {
        "n": len(ordered),
        "mean": round(sum(ordered) / len(ordered), 1),
        "median": ordered[len(ordered) // 2],
        "p95": ordered[rank],
        "max": ordered[-1],
    }
