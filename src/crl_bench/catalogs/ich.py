"""Verified ICH guideline catalog.

Discovery: ICH's admin API was probed first and does not expose the guideline list in a
usable form (see ``DISCOVERY``), so the catalog starts from a committed seed. Every seed
entry is verified against the live PDF on database.ich.org: HTTP 200, ``application/pdf``,
and both the code and a distinctive title word present in the page-1 text. Entries that fail
are kept with ``verified: false`` and the reason is recorded in the meta.

ICH texts are copyrighted: PDFs live under git-ignored ``data/raw/ich/`` and only metadata
and hashes are committed.

The seed file is JSON (a subset of YAML), so no YAML dependency is needed.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.parse import unquote

import pypdfium2
from pydantic import BaseModel, ConfigDict, Field

from crl_bench.catalogs.citations import normalize_ich_code
from crl_bench.hashing import sha256_bytes, sha256_text
from crl_bench.ingest.download import DownloadError, Opener, https_open
from crl_bench.ingest.snapshot import SnapshotError, guard_frozen, to_jsonl, write_snapshot
from crl_bench.io import atomic_write_bytes
from crl_bench.schemas import IchCatalogMeta, IchRecord

PDF_BASE = "https://database.ich.org/sites/default/files/"
SEED_PATH = Path("data/catalogs/ich-seed.yaml")
MIN_INTERVAL_S = 0.5
DISCOVERY = (
    "seed list verified against database.ich.org PDFs; admin.ich.org API probed (9 requests): "
    "bundles guideline, guideline_item, accordion and basic_page are empty, /nodes?bundle=page "
    "lists 121 pages capped at 10 per response with the guideline lists inside nested "
    "paragraphs, so it was not used"
)
_STEM = "catalog-ich"
_REVISION = re.compile(r"\((R\d)\)$")


class IchSeedEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str  # normalised, e.g. "Q1A(R2)"
    title: str
    files: list[str] = Field(max_length=3)  # server file names (as in the URL); primary first
    word: str | None = None  # distinctive title word expected on page 1


class IchCatalogError(RuntimeError):
    pass


def load_seed(path: Path) -> list[IchSeedEntry]:
    entries = [
        IchSeedEntry.model_validate(e) for e in json.loads(path.read_text("utf-8"))["entries"]
    ]
    codes = [e.code for e in entries]
    if len(set(codes)) != len(codes):
        raise IchCatalogError("duplicate codes in the ICH seed")
    for e in entries:
        if normalize_ich_code(e.code) != e.code:
            raise IchCatalogError(f"seed code {e.code!r} is not normalised")
        for name in e.files:
            plain = unquote(name)
            if any(bad in plain for bad in ("/", "\\", "..")):
                raise IchCatalogError(f"seed file name {name!r} for {e.code} is not a bare name")
    return entries


def _title_word(entry: IchSeedEntry) -> str:
    return entry.word or max(re.findall(r"[A-Za-z]{5,}", entry.title), key=len, default="")


def page_one_text(pdf: bytes) -> str:
    doc = pypdfium2.PdfDocument(pdf)
    try:
        page = doc[0]
        try:
            textpage = page.get_textpage()
            try:
                return str(textpage.get_text_range())
            finally:
                textpage.close()
        finally:
            page.close()
    finally:
        doc.close()


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text).casefold()


def verify_pdf(pdf: bytes, code: str, word: str) -> str | None:
    """``None`` when page 1 shows both the code and the title word, else the reason."""
    try:
        text = page_one_text(pdf)
    except Exception as exc:
        return f"unreadable PDF: {exc}"
    squashed = _squash(text)
    # Token boundary, tolerant of extraction spacing: "E1" must not match inside "E14" or "XE1".
    # (After the whitespace squash "ICH Q1A" fuses into "ichq1a", so the boundary is checked
    # on the unsquashed text with optional whitespace between the code's characters.)
    spaced = r"\s*".join(re.escape(c) for c in code)
    if not re.search(rf"(?<![A-Za-z0-9]){spaced}(?![A-Za-z0-9])", text, re.IGNORECASE):
        return f"code {code} not on page 1"
    if word and _squash(word) not in squashed:
        return f"title word {word!r} not on page 1"
    return None


def _fetch_pdf(url: str, opener: Opener) -> bytes:
    with opener(url) as response:
        headers = getattr(response, "headers", None)
        content_type = headers.get_content_type() if headers is not None else None
        if content_type != "application/pdf":
            raise IchCatalogError(f"content type {content_type!r}, not application/pdf")
        data = response.read()
    if not data.startswith(b"%PDF-"):
        raise IchCatalogError("body is not a PDF")
    return data


def _record(entry: IchSeedEntry, url: str | None, sha: str | None) -> IchRecord:
    m = _REVISION.search(entry.code)
    return IchRecord(
        code=entry.code,
        family=entry.code[0],  # type: ignore[arg-type]
        title=entry.title,
        version=m.group(1) if m else None,
        pdf_url=url,
        pdf_sha256=sha,
        verified=url is not None,
    )


def covers(codes: set[str], cited: str) -> bool:
    """A cited code is covered by itself or, when bare, by any of its specific revisions."""
    return cited in codes or ("(" not in cited and any(c.startswith(cited + "(R") for c in codes))


def catalog_paths(manifest_dir: Path, fetch_date: date) -> tuple[Path, Path]:
    stem = f"{_STEM}-{fetch_date.isoformat()}"
    return manifest_dir / f"{stem}.jsonl", manifest_dir / f"{stem}.meta.json"


def _existing_meta(manifest_dir: Path) -> IchCatalogMeta | None:
    metas = sorted(manifest_dir.glob(f"{_STEM}-*.meta.json"))
    if len(metas) > 1:
        raise SnapshotError(f"several frozen ICH catalogs found: {[m.name for m in metas]}")
    return IchCatalogMeta.model_validate_json(metas[0].read_text("utf-8")) if metas else None


def build_ich_catalog(
    raw_dir: Path,
    manifest_dir: Path,
    seed_path: Path,
    cited_codes: set[str],
    letters_export: date,
    *,
    today: date | None = None,
    opener: Opener = https_open,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[IchCatalogMeta, list[IchRecord]]:
    entries = load_seed(seed_path)
    missing = sorted(c for c in cited_codes if not covers({e.code for e in entries}, c))
    if missing:
        raise IchCatalogError(f"ICH seed lacks codes cited by the letters: {missing}")

    previous = _existing_meta(manifest_dir)
    fetch_date = previous.fetch_date if previous else (today or datetime.now(UTC).date())
    manifest_path, meta_path = catalog_paths(manifest_dir, fetch_date)
    records: list[IchRecord] = []
    unverified: dict[str, str] = {}
    first_request = True
    for entry in entries:
        word = _title_word(entry)
        record: IchRecord | None = None
        reasons: list[str] = []
        for name in entry.files:
            cached = raw_dir / "ich" / unquote(name)
            url = PDF_BASE + name
            if cached.is_file():
                data = cached.read_bytes()
            else:
                if not first_request:
                    sleep(MIN_INTERVAL_S)
                first_request = False
                try:
                    data = _fetch_pdf(url, opener)
                except (IchCatalogError, DownloadError, urllib.error.URLError, OSError) as exc:
                    reasons.append(f"{name}: {exc}")
                    continue
            problem = verify_pdf(data, entry.code, word)
            if problem is not None:
                reasons.append(f"{name}: {problem}")
                continue
            atomic_write_bytes(cached, data)
            record = _record(entry, url, sha256_bytes(data))
            break
        if record is None:
            record = _record(entry, None, None)
            unverified[entry.code] = "; ".join(reasons) or "no candidate PDF in the seed"
        records.append(record)

    records.sort(key=lambda r: (r.family, r.code))
    manifest_text = to_jsonl(records)
    manifest_sha = sha256_text(manifest_text)
    guard_frozen(
        previous.manifest_sha256 if previous else None, manifest_sha, meta_path, "ICH catalog"
    )
    meta = previous or IchCatalogMeta(
        source="ich_seed",
        discovery=DISCOVERY,
        seed_sha256=sha256_bytes(seed_path.read_bytes()),
        fetch_date=fetch_date,
        letters_export_date=letters_export,
        cited_codes=sorted(cited_codes),
        record_count=len(records),
        verified_count=sum(r.verified for r in records),
        unverified=dict(sorted(unverified.items())),
        manifest_sha256=manifest_sha,
    )
    write_snapshot(manifest_path, manifest_text, meta_path, meta)
    return meta, records


def load_ich_records(manifest_dir: Path) -> list[IchRecord]:
    """Load the frozen ICH catalog, verifying its sha256 against the meta."""
    meta = _existing_meta(manifest_dir)
    if meta is None:
        raise SnapshotError("ICH catalog not found; run `crl-bench catalog ich`")
    manifest_path, _ = catalog_paths(manifest_dir, meta.fetch_date)
    data = manifest_path.read_bytes()
    if sha256_bytes(data) != meta.manifest_sha256:
        raise SnapshotError("ICH catalog manifest sha256 does not match its meta")
    records = [IchRecord.model_validate_json(x) for x in data.decode("utf-8").splitlines()]
    if len(records) != meta.record_count:
        raise SnapshotError(
            f"ICH catalog has {len(records)} rows but its meta says {meta.record_count}"
        )
    return records
