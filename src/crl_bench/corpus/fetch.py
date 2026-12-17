"""Corpus fetch: which documents the retrieval corpus holds, and their sha-pinned bytes.

``select_documents`` is pure and deterministic. ``fetch_corpus`` is polite (guidance and ICH
requests at least ``PACE_S`` apart, 429/5xx retried with ``Retry-After``), resumable (files
already on disk whose sha matches are never fetched again) and sha-pinned: the first complete
run freezes ``corpus-sources-<version>.jsonl``; later runs pin every document to it, so a
changed upstream file raises ``ShaMismatchError`` before anything is written (a deliberate
re-freeze, like the D-014 catalogs). Nothing here writes text to a committed location.
"""

from __future__ import annotations

import json
import random
import re
import time
import urllib.error
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import IO, Literal, cast
from urllib.parse import unquote, urlparse

from pydantic import BaseModel, ConfigDict

from crl_bench.catalogs.ecfr import BASE, EcfrClient, EcfrError, part_of
from crl_bench.corpus.ich_dates import IchChains, IchDate, ich_validity
from crl_bench.corpus.ids import cfr_doc_id, guidance_doc_id, ich_doc_id
from crl_bench.hashing import sha256_bytes, sha256_file
from crl_bench.ingest.download import DownloadError, ShaMismatchError, check_url, download
from crl_bench.ingest.snapshot import SnapshotError, guard_frozen, to_jsonl, write_snapshot
from crl_bench.references.resolve import Catalogs
from crl_bench.schemas import (
    CorpusKind,
    GoldLetter,
    GuidanceRecord,
    LetterReference,
    RetrievalConfig,
)

PACE_S = 1.0
RETRIES = 3
MAX_CONSECUTIVE_TRANSIENT = 3
MAX_PDF_BYTES = 100 * 1024 * 1024
MAX_RETRY_AFTER_S = 120.0
_CHUNK = 1 << 20
_CENTERS = frozenset(
    {"Center for Drug Evaluation and Research", "Center for Biologics Evaluation and Research"}
)
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

Reason = Literal["cited", "gold", "distractor", "cfr_part", "ich_catalog"]
Status = Literal["ok", "removed", "missing"]
HeaderOpener = Callable[[str, Mapping[str, str] | None], AbstractContextManager[IO[bytes]]]
_KIND_ORDER: dict[CorpusKind, int] = {"cfr": 0, "ich": 1, "fda_guidance": 2}


class CorpusSelectionError(ValueError):
    pass


class TransientFetchError(DownloadError):
    """429/5xx/network failure that survived every retry: a rerun may succeed."""


@dataclass(frozen=True, slots=True)
class DocSelection:
    kind: CorpusKind
    source_id: str
    version: str
    url: str | None
    expected_sha256: str | None
    reason: Reason
    doc_id: str
    removed: bool = False  # cfr only: no text exists for this version
    valid_to: date | None = None  # cfr: next version's date; ich: next revision in its chain
    valid_from: date | None = None  # ich only (ich-dates.yaml)


@dataclass(frozen=True, slots=True)
class FetchResult:
    fetched: int
    reused: int
    missing: list[tuple[str, str]]  # (source_id, reason)
    removed: int
    total_bytes: int
    requests: int  # network requests made (retries included)
    complete: bool  # False when a retryable failure left the manifest unwritten
    manifest_path: Path | None
    stopped_early: bool = False  # the circuit breaker tripped


class SourceRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str
    kind: CorpusKind
    source_id: str
    version: str
    reason: Reason
    url: str | None
    status: Status
    sha256: str | None
    bytes: int | None
    valid_from: date | None = None  # ich only; cfr carries it in `version`, guidance has none (R2)
    valid_to: date | None
    detail: str | None  # why a document is missing


class SourcesMeta(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    profile: str
    doc_count: int
    ok_count: int
    removed_count: int
    counts_by_kind: dict[str, int]
    missing: dict[str, str]
    total_bytes: int
    manifest_sha256: str


# ---- selection -----------------------------------------------------------------------------


def load_references(manifest_dir: Path) -> list[LetterReference]:
    """The frozen reference inventory (``references-*.jsonl``); exactly one must exist."""
    paths = sorted(manifest_dir.glob("references-*.jsonl"))
    if len(paths) != 1:
        raise SnapshotError(
            f"expected one references manifest in {manifest_dir}, found {len(paths)}; "
            "run `crl-bench references letters`"
        )
    return [
        LetterReference.model_validate_json(line)
        for line in paths[0].read_text("utf-8").splitlines()
    ]


def _guidance_targets(references: Iterable[LetterReference]) -> set[str]:
    return {t for r in references if r.ref.kind == "fda_guidance" for t in r.targets}


def gold_guidance_targets(golds: Iterable[GoldLetter], guidance_ids: Iterable[str]) -> set[str]:
    """Guidance ids cited by frozen gold references (C12). CFR and ICH targets are not guidance
    ids and are dropped: the CFR versions and every verified ICH revision are selected anyway."""
    known = set(guidance_ids)
    return {
        t
        for g in golds
        for d in g.deficiencies
        for r in d.references
        for t in r.targets
        if t in known
    }


def _select_guidance(
    records: Sequence[GuidanceRecord],
    cited: set[str],
    gold: set[str],
    cfg: RetrievalConfig,
) -> list[DocSelection]:
    by_id = {r.guidance_id: r for r in records}
    unknown = sorted((cited | gold) - by_id.keys())
    if unknown:
        raise CorpusSelectionError(f"guidance targets not in the catalog: {unknown}")
    chosen: dict[str, Reason] = {g: "cited" for g in cited}
    chosen.update({g: "gold" for g in gold - cited})

    def in_scope(r: GuidanceRecord) -> bool:
        return bool(r.pdf_url) and bool(_CENTERS & set(r.center))

    pool = sorted((r for r in records if in_scope(r) and r.guidance_id not in chosen), key=_gid)
    if cfg.corpus.profile == "full":
        picked = pool
    else:
        pool = [r for r in pool if r.issue_date is not None]
        have = sum(1 for g in chosen if by_id[g].pdf_url)
        need = max(0, cfg.corpus.guidance_total - have)
        rng = random.Random(cfg.corpus.distractor_seed)  # noqa: S311 (not cryptographic)
        picked = sorted(rng.sample(pool, min(need, len(pool))), key=_gid)
    chosen.update({r.guidance_id: "distractor" for r in picked})
    return [
        DocSelection(
            "fda_guidance",
            gid,
            _issued(by_id[gid]),
            by_id[gid].pdf_url,
            None,
            reason,
            guidance_doc_id(gid),
        )
        for gid, reason in sorted(chosen.items())
    ]


def _issued(r: GuidanceRecord) -> str:
    return r.issue_date.isoformat() if r.issue_date else "undated"


def _gid(r: GuidanceRecord) -> str:
    return r.guidance_id


def select_documents(
    catalogs: Catalogs,
    references: Iterable[LetterReference],
    cfg: RetrievalConfig,
    *,
    gold_targets: Iterable[str] = (),
    ich_dates: Mapping[str, IchDate],
    ich_chains: IchChains,
) -> list[DocSelection]:
    """Every document the corpus holds under ``cfg.corpus.profile``, in a stable order.

    ``references`` is the letters' reference inventory (cited guidance); ``gold_targets`` are
    guidance ids cited by gold references (empty until the gold freeze). Every verified ICH
    revision is selected; ``ich_dates``/``ich_chains`` give each its validity window and the
    build refuses an undated revision or a chain that is not mutually exclusive. doc ids are
    asserted unique, so two inputs never silently share one document.
    """
    versions = sorted(catalogs.ecfr.iter_versions())
    out: list[DocSelection] = []
    for i, (section, when, removed) in enumerate(versions):
        nxt = versions[i + 1] if i + 1 < len(versions) else None
        valid_to = nxt[1] if nxt and nxt[0] == section else None
        out.append(
            DocSelection(
                "cfr",
                section,
                when.isoformat(),
                f"{BASE}/full/{when.isoformat()}/title-21.xml"
                f"?part={part_of(section)}&section={section}",
                None,
                "cfr_part",
                cfr_doc_id(section, when),
                removed=removed,
                valid_to=valid_to,
            )
        )
    verified = [r for r in catalogs.ich if r.verified and r.pdf_url and r.pdf_sha256]
    windows = ich_validity([r.code for r in verified], ich_dates, ich_chains)
    out += [
        DocSelection(
            "ich",
            r.code,
            r.version or "base",
            r.pdf_url,
            r.pdf_sha256,
            "ich_catalog",
            ich_doc_id(r.code),
            valid_from=windows[r.code][0],
            valid_to=windows[r.code][1],
        )
        for r in sorted(verified, key=lambda r: r.code)
    ]
    out += _select_guidance(
        catalogs.guidance, _guidance_targets(references), set(gold_targets), cfg
    )
    ids = [d.doc_id for d in out]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise CorpusSelectionError(f"doc_id collision: {dup[:5]}")
    return sorted(out, key=lambda d: (_KIND_ORDER[d.kind], d.doc_id))


# ---- polite transport ----------------------------------------------------------------------


class _Pacer:
    def __init__(
        self, interval: float, sleep: Callable[[float], None], clock: Callable[[], float]
    ) -> None:
        self._interval, self._sleep, self._clock = interval, sleep, clock
        self._last: float | None = None
        self.requests = 0

    def wait(self) -> None:
        if self._last is not None:
            gap = self._last + self._interval - self._clock()
            if gap > 0:
                self._sleep(gap)
        self._last = self._clock()
        self.requests += 1


class _PdfBody:
    """Reads a response, refusing a non-PDF body or one over ``MAX_PDF_BYTES``."""

    def __init__(self, response: IO[bytes], url: str) -> None:
        self._response, self._url, self._seen = response, url, 0

    def read(self, size: int = -1) -> bytes:
        data = self._response.read(size)
        if self._seen == 0 and data and not data.startswith(b"%PDF-"):
            raise DownloadError(f"{self._url}: not a PDF (body does not start with %PDF-)")
        if self._seen == 0 and not data:
            return data
        self._seen += len(data)
        if self._seen > MAX_PDF_BYTES:
            raise DownloadError(f"{self._url}: response exceeds {MAX_PDF_BYTES} bytes")
        return data


def _retry_delay(exc: urllib.error.HTTPError, attempt: int) -> float:
    """Seconds to wait before retrying: ``Retry-After`` when it is a number of seconds.

    An HTTP-date ``Retry-After`` (or any unparsable value) is not interpreted; the wait falls
    back to the linear backoff ``2 s * attempt``, which is the safe side for a polite client.
    """
    raw = exc.headers.get("Retry-After") if exc.headers is not None else None
    try:
        return min(max(float(raw), 0.0), MAX_RETRY_AFTER_S) if raw is not None else 2.0 * attempt
    except ValueError:
        return 2.0 * attempt


def _open_retrying(
    opener: HeaderOpener,
    url: str,
    headers: Mapping[str, str] | None,
    stack: ExitStack,
    pacer: _Pacer,
    sleep: Callable[[float], None],
) -> IO[bytes]:
    """Open ``url``; 429/5xx/network errors retry ``RETRIES`` times (honouring Retry-After).

    A non-429 4xx is permanent (``DownloadError``); exhausted retries are
    ``TransientFetchError``, so a rerun may succeed.
    """
    check_url(url)
    for attempt in range(1, RETRIES + 2):
        pacer.wait()
        try:
            return stack.enter_context(opener(url, headers))
        except urllib.error.HTTPError as exc:
            if exc.code != 429 and exc.code < 500:
                raise DownloadError(f"{url}: HTTP {exc.code}") from exc
            failure, delay = f"HTTP {exc.code}", _retry_delay(exc, attempt)
        except OSError as exc:
            failure, delay = f"network error: {exc}", 2.0 * attempt
        if attempt > RETRIES:
            raise TransientFetchError(f"{url}: {failure} after {RETRIES} retries")
        sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


def _polite_pdf_opener(
    opener: HeaderOpener, pacer: _Pacer, sleep: Callable[[float], None]
) -> Callable[[str], AbstractContextManager[IO[bytes]]]:
    @contextmanager
    def _open(url: str) -> Iterator[IO[bytes]]:
        with ExitStack() as stack:
            response = _open_retrying(opener, url, None, stack, pacer, sleep)
            yield cast(IO[bytes], _PdfBody(response, url))

    return _open


def _retrying_ecfr_opener(
    opener: HeaderOpener, pacer: _Pacer, sleep: Callable[[float], None]
) -> Callable[[str, Mapping[str, str]], AbstractContextManager[IO[bytes]]]:
    @contextmanager
    def _open(url: str, headers: Mapping[str, str]) -> Iterator[IO[bytes]]:
        with ExitStack() as stack:
            yield _open_retrying(opener, url, headers, stack, pacer, sleep)

    return _open


# ---- fetch ---------------------------------------------------------------------------------


def sources_paths(manifest_dir: Path, version: str) -> tuple[Path, Path]:
    stem = f"corpus-sources-{version}"
    return manifest_dir / f"{stem}.jsonl", manifest_dir / f"{stem}.meta.json"


@dataclass(frozen=True, slots=True)
class _Frozen:
    meta: SourcesMeta | None
    shas: dict[str, str]  # doc_id -> pinned sha256
    gaps: dict[str, str]  # doc_id -> why (permanent gaps are not requested again)
    ids: frozenset[str]
    rows: dict[str, SourceRow] = field(default_factory=dict)


def _load_frozen(manifest_dir: Path, version: str) -> _Frozen:
    manifest_path, meta_path = sources_paths(manifest_dir, version)
    if not meta_path.is_file():
        return _Frozen(None, {}, {}, frozenset())
    meta = SourcesMeta.model_validate_json(meta_path.read_text("utf-8"))
    data = manifest_path.read_bytes()
    if sha256_bytes(data) != meta.manifest_sha256:
        raise SnapshotError(f"{manifest_path.name} does not match its meta")
    rows = [SourceRow.model_validate_json(x) for x in data.decode("utf-8").splitlines()]
    return _Frozen(
        meta,
        {r.doc_id: r.sha256 for r in rows if r.sha256},
        {r.doc_id: r.detail or "" for r in rows if r.status == "missing"},
        frozenset(r.doc_id for r in rows),
        {r.doc_id: r for r in rows},
    )


def _drifted(doc: DocSelection, row: SourceRow) -> list[str]:
    """The fields in which a selected document differs from its frozen row."""
    pairs = {
        "version": (doc.version, row.version),
        "url": (doc.url, row.url),
        "valid_from": (doc.valid_from, row.valid_from),
        "valid_to": (doc.valid_to, row.valid_to),
    }
    out = [name for name, (a, b) in pairs.items() if a != b]
    if (
        doc.expected_sha256 is not None
        and row.sha256 is not None
        and doc.expected_sha256 != row.sha256
    ):
        out.append("expected_sha256")
    return out


def _read_ledger(path: Path) -> dict[str, str]:
    shas: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text("utf-8").splitlines():
            try:
                row = json.loads(line)
                shas[row["doc_id"]] = row["sha256"]
            except (ValueError, KeyError, TypeError):  # a line cut short by an interrupt
                continue
    return shas


def source_file(
    raw_dir: Path, kind: CorpusKind, source_id: str, doc_id: str, version: str, url: str | None
) -> Path:
    """Where a fetched source lives under ``raw_dir`` (an eCFR section XML or a PDF)."""
    if kind == "cfr":
        return raw_dir / "ecfr" / f"section-{version}-{source_id}.xml"
    if kind == "ich":
        return raw_dir / "ich" / unquote(Path(urlparse(url or "").path).name)
    name = source_id if _SAFE_NAME.fullmatch(source_id) else doc_id
    return raw_dir / "fda-guidance" / "pdfs" / f"{name}.pdf"


def _pdf_path(raw_dir: Path, doc: DocSelection) -> Path:
    return source_file(raw_dir, doc.kind, doc.source_id, doc.doc_id, doc.version, doc.url)


def fetch_corpus(
    selection: Sequence[DocSelection],
    raw_dir: Path,
    opener: HeaderOpener,
    *,
    manifest_dir: Path,
    version: str = "v1",
    profile: str = "full",
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    pace: float = PACE_S,
    progress: Callable[[str], None] | None = None,
    refreeze: bool = False,
) -> FetchResult:
    """Fetch every selected document, then freeze (or verify) the sources manifest.

    Reruns only hit the network for what is missing; with everything present and matching
    their shas there are zero requests. A retryable failure leaves ``complete=False`` and the
    manifest unwritten so the next run can finish; permanent gaps (no PDF link, 404, non-PDF)
    are recorded as ``missing`` rows. After ``MAX_CONSECUTIVE_TRANSIENT`` retryable failures in
    a row the run stops (``stopped_early``) instead of hammering a struggling host.

    A frozen manifest pins every document's sha and fixes the document set: a selection that
    differs from it is refused before anything is fetched, unless ``refreeze`` (a deliberate,
    flagged re-freeze that still verifies every byte against the old pins).
    """
    frozen = _load_frozen(manifest_dir, version)
    frozen_meta, gaps = frozen.meta, frozen.gaps
    if frozen_meta is not None and not refreeze:
        chosen = {d.doc_id for d in selection}
        absent, dropped = sorted(chosen - frozen.ids), sorted(frozen.ids - chosen)
        changed = sorted(
            f"{d.doc_id} ({', '.join(f)})"
            for d in selection
            if d.doc_id in frozen.rows and (f := _drifted(d, frozen.rows[d.doc_id]))
        )
        if changed:
            raise SnapshotError(
                f"the selection changes {len(changed)} documents of the frozen "
                f"corpus-sources-{version} manifest, e.g. {changed[:3]}; nothing was fetched. "
                "Re-freeze deliberately with --refreeze"
            )
        if absent or dropped:
            raise SnapshotError(
                f"the selection differs from the frozen corpus-sources-{version} manifest "
                f"({len(absent)} documents absent from it, e.g. {absent[:3]}; {len(dropped)} "
                f"frozen documents not selected, e.g. {dropped[:3]}); nothing was fetched. "
                "Re-freeze deliberately with --refreeze"
            )
    ledger_path = raw_dir / f"corpus-fetch-{version}.progress.jsonl"
    ledger = _read_ledger(ledger_path)
    pacer = _Pacer(pace, sleep, clock)
    pdf_opener = _polite_pdf_opener(opener, pacer, sleep)
    ecfr_pacer = _Pacer(0.0, sleep, clock)  # EcfrClient paces itself; this only counts
    ecfr = EcfrClient(
        raw_dir, _retrying_ecfr_opener(opener, ecfr_pacer, sleep), sleep=sleep, clock=clock
    )
    rows: list[SourceRow] = []
    fetched = reused = transient = streak = 0
    stopped = False
    # ``streak`` counts consecutive retryable failures; only a successful request resets it

    for n, doc in enumerate(selection, 1):
        pinned = doc.expected_sha256 or frozen.shas.get(doc.doc_id)
        status: Status = "ok"
        sha: str | None = None
        size: int | None = None
        detail: str | None = None
        try:
            if doc.removed:
                status = "removed"
            elif doc.url is None:
                status, detail = "missing", "no pdf_url in the catalog"
            elif doc.doc_id in gaps:  # a frozen permanent gap is not asked for again
                status, detail = "missing", gaps[doc.doc_id]
            elif doc.kind == "cfr":
                cached = (raw_dir / "ecfr" / f"section-{doc.version}-{doc.source_id}.xml").is_file()
                data = ecfr.section_xml(date.fromisoformat(doc.version), doc.source_id)
                sha, size = sha256_bytes(data), len(data)
                if pinned is not None and sha != pinned:
                    raise ShaMismatchError(f"{doc.url}: sha256 {sha} != expected {pinned}")
                reused, fetched = reused + cached, fetched + (not cached)
                if not cached:  # a request was made and succeeded
                    streak = 0
            else:
                dest = _pdf_path(raw_dir, doc)
                local = sha256_file(dest) if dest.is_file() else None
                if local is not None and local == (pinned or ledger.get(doc.doc_id)):
                    sha, size = local, dest.stat().st_size
                    reused += 1
                else:
                    got = download(doc.url, dest, expected_sha256=pinned, opener=pdf_opener)
                    sha, size = got.sha256, got.size
                    fetched += 1
                    streak = 0
                    ledger_path.parent.mkdir(parents=True, exist_ok=True)
                    with ledger_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"doc_id": doc.doc_id, "sha256": sha}) + "\n")
        except ShaMismatchError:
            raise
        except (TransientFetchError, EcfrError) as exc:
            if isinstance(exc, TransientFetchError) or isinstance(exc.__cause__, OSError):
                status, detail = "missing", f"transient: {exc}"
                transient, streak = transient + 1, streak + 1
            else:
                status, detail = "missing", str(exc)
        except DownloadError as exc:
            status, detail = "missing", str(exc)
        rows.append(
            SourceRow(
                doc_id=doc.doc_id,
                kind=doc.kind,
                source_id=doc.source_id,
                version=doc.version,
                reason=doc.reason,
                url=doc.url,
                status=status,
                sha256=sha,
                bytes=size,
                valid_from=doc.valid_from,
                valid_to=doc.valid_to,
                detail=detail,
            )
        )
        if progress and n % 50 == 0:
            progress(f"{n}/{len(selection)} fetched={fetched} reused={reused}")
        if streak >= MAX_CONSECUTIVE_TRANSIENT:
            stopped = True
            break

    rows.sort(key=lambda r: r.doc_id)
    missing = [(r.source_id, r.detail or "") for r in rows if r.status == "missing"]
    removed = sum(r.status == "removed" for r in rows)
    total_bytes = sum(r.bytes or 0 for r in rows)
    requests = pacer.requests + ecfr_pacer.requests
    if transient:
        return FetchResult(
            fetched, reused, missing, removed, total_bytes, requests, False, None, stopped
        )
    manifest_path, meta_path = sources_paths(manifest_dir, version)
    text = to_jsonl(rows)
    manifest_sha = sha256_bytes(text.encode("utf-8"))
    guard_frozen(
        None if refreeze or frozen_meta is None else frozen_meta.manifest_sha256,
        manifest_sha,
        meta_path,
        "corpus sources",
    )
    if frozen_meta is None or frozen_meta.manifest_sha256 != manifest_sha:
        by_kind: dict[str, int] = {}
        for r in rows:
            by_kind[r.kind] = by_kind.get(r.kind, 0) + (r.status == "ok")
        meta = SourcesMeta(
            version=version,
            profile=profile,
            doc_count=len(rows),
            ok_count=sum(r.status == "ok" for r in rows),
            removed_count=removed,
            counts_by_kind=dict(sorted(by_kind.items())),
            missing={r.doc_id: r.detail or "" for r in rows if r.status == "missing"},
            total_bytes=total_bytes,
            manifest_sha256=manifest_sha,
        )
        write_snapshot(manifest_path, text, meta_path, meta)
    return FetchResult(
        fetched, reused, missing, removed, total_bytes, requests, True, manifest_path
    )
