"""Frozen snapshot of FDA's official guidance catalog.

The catalog is the JSON behind "Search for FDA Guidance Documents". It lists *current*
documents only, so a title absent from it is never evidence that a citation is invalid.
Fields arrive as HTML snippets; they are parsed with ``html.parser`` and unescaped with
``html.unescape``. Records that have no title link cannot be identified and are counted in
the meta (``records_without_link``), never silently dropped.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse

from crl_bench.hashing import sha256_bytes, sha256_text
from crl_bench.ingest.download import Opener, download, https_open
from crl_bench.ingest.snapshot import SnapshotError, guard_frozen, to_jsonl, write_snapshot
from crl_bench.schemas import GuidanceCatalogMeta, GuidanceRecord

CATALOG_URL = "https://www.fda.gov/files/api/datatables/static/search-for-guidance.json"
_BASE = "https://www.fda.gov"
_PDF_PATH = re.compile(r"^/media/\d+/download$")
_STEM = "catalog-fda-guidance"
_SEP = "\x00"  # emitted for block-level tags so adjacent text nodes never fuse
_BLOCK_TAGS = frozenset({"br", "p", "div", "li"})


@dataclass(frozen=True, slots=True)
class GuidanceIngestResult:
    meta: GuidanceCatalogMeta
    records: list[GuidanceRecord]


class _Snippet(HTMLParser):
    """Collects the text of an HTML snippet and the ``(href, text)`` of each anchor."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.text: list[str] = []
        self.anchors: list[tuple[str, str]] = []
        self._open: list[str | None] = []  # href of each open <a>, innermost last
        self._anchor_text: list[list[str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _BLOCK_TAGS:
            self.handle_data(_SEP)
        if tag == "a":
            self._open.append(dict(attrs).get("href") or "")
            self._anchor_text.append([])

    def handle_endtag(self, tag: str) -> None:
        if tag in _BLOCK_TAGS:
            self.handle_data(_SEP)
        if tag == "a" and self._open:
            self.anchors.append(
                (self._open.pop() or "", _collapse("".join(self._anchor_text.pop())))
            )

    def handle_data(self, data: str) -> None:
        self.text.append(data)
        for parts in self._anchor_text:
            parts.append(data)


def _collapse(text: str) -> str:
    return " ".join(text.replace(_SEP, " ").split())


def _parse(snippet: str) -> _Snippet:
    parser = _Snippet()
    parser.feed(snippet)
    parser.close()
    return parser


def _parts(value: object) -> list[str]:
    """Separator-split, unescaped, trimmed, non-empty parts of a snippet, in order."""
    if not isinstance(value, str):
        return []
    raw = "".join(_parse(value).text)
    return [p for part in raw.split(_SEP) if (p := _collapse(html.unescape(part)))]


def _plain(value: object) -> str | None:
    """Parts joined by one space; ``None`` when empty."""
    return " ".join(_parts(value)) or None


def _docket(value: object) -> str | None:
    text = _plain(value)
    if text is not None:
        text = text.removesuffix(".").rstrip()
    if text is None or text.casefold() == "none found":
        return None
    return text or None


def _slug(href: str) -> str:
    return urlparse(href).path.rstrip("/").rsplit("/", 1)[-1]


def _label(index: int, title: str | None) -> str:
    return f"record {index}" + (f" ({title!r})" if title else "")


def parse_record(index: int, raw: dict[str, object]) -> GuidanceRecord | None:
    """Parse one catalog row; ``None`` means the row has no usable title link."""
    title_html = raw.get("title")
    anchors = _parse(title_html).anchors if isinstance(title_html, str) else []
    link = next(((h, t) for h, t in anchors if _slug(h)), None)
    if link is None:
        return None
    href, title = link
    if not title:
        raise SnapshotError(f"{_label(index, _slug(href))}: empty title")
    status = (_plain(raw.get("field_final_guidance_1")) or "").casefold()
    if status not in ("final", "draft"):
        raise SnapshotError(
            f"{_label(index, title)}: unexpected status {raw.get('field_final_guidance_1')!r}"
        )

    issue_date: date | None = None
    if (date_text := _plain(raw.get("field_issue_datetime"))) is not None:
        try:
            issue_date = datetime.strptime(date_text, "%m/%d/%Y").date()
        except ValueError:
            raise SnapshotError(f"{_label(index, title)}: bad issue date {date_text!r}") from None

    pdf_url: str | None = None
    media = raw.get("field_associated_media_2")
    media_anchors = _parse(media).anchors if isinstance(media, str) else []
    if media_anchors:
        pdf_href = media_anchors[0][0]
        if not _PDF_PATH.fullmatch(pdf_href):
            raise SnapshotError(f"{_label(index, title)}: unexpected media link {pdf_href!r}")
        pdf_url = urljoin(_BASE, pdf_href)

    return GuidanceRecord(
        guidance_id=_slug(href),
        title=title,
        status="final" if status == "final" else "draft",
        issue_date=issue_date,
        docket=_docket(raw.get("field_docket_number")),
        center=_parts(raw.get("field_center")),
        office=_parts(raw.get("field_issuing_office_taxonomy")),
        communication_type=_plain(raw.get("field_communication_type")),
        page_url=urljoin(_BASE, href),
        pdf_url=pdf_url,
    )


def parse_catalog(data: bytes) -> tuple[list[GuidanceRecord], int]:
    """Parse the JSON body into (records sorted by id, count of rows without a title link)."""
    try:
        rows = json.loads(data)
    except json.JSONDecodeError as exc:
        raise SnapshotError(f"guidance catalog is not valid JSON: {exc}") from exc
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise SnapshotError("guidance catalog must be a JSON list of objects")
    records: list[GuidanceRecord] = []
    seen: dict[str, str] = {}
    without_link = 0
    for index, row in enumerate(rows):
        record = parse_record(index, row)
        if record is None:
            without_link += 1
            continue
        if record.guidance_id in seen:
            raise SnapshotError(
                f"duplicate guidance slug {record.guidance_id!r}: "
                f"{seen[record.guidance_id]!r} and {record.title!r}"
            )
        seen[record.guidance_id] = record.title
        records.append(record)
    records.sort(key=lambda r: r.guidance_id)
    return records, without_link


def catalog_paths(manifest_dir: Path, fetch_date: date) -> tuple[Path, Path]:
    stem = f"{_STEM}-{fetch_date.isoformat()}"
    return manifest_dir / f"{stem}.jsonl", manifest_dir / f"{stem}.meta.json"


def _existing_meta(manifest_dir: Path) -> GuidanceCatalogMeta | None:
    metas = sorted(manifest_dir.glob(f"{_STEM}-*.meta.json"))
    if len(metas) > 1:
        raise SnapshotError(f"several frozen guidance catalogs found: {[m.name for m in metas]}")
    return GuidanceCatalogMeta.model_validate_json(metas[0].read_text("utf-8")) if metas else None


def load_guidance_records(manifest_dir: Path) -> list[GuidanceRecord]:
    """Load the frozen catalog, verifying its sha256 against the meta."""
    meta = _existing_meta(manifest_dir)
    if meta is None:
        raise SnapshotError("guidance catalog not found; run `catalog fda-guidance`")
    manifest_path, _ = catalog_paths(manifest_dir, meta.fetch_date)
    manifest_bytes = manifest_path.read_bytes()
    if sha256_bytes(manifest_bytes) != meta.manifest_sha256:
        raise SnapshotError("guidance catalog manifest sha256 does not match its meta")
    records = [
        GuidanceRecord.model_validate_json(line)
        for line in manifest_bytes.decode("utf-8").splitlines()
    ]
    if len(records) != meta.record_count:
        raise SnapshotError(
            f"guidance catalog has {len(records)} rows but its meta says {meta.record_count}"
        )
    return records


def ingest_fda_guidance(
    raw_dir: Path,
    manifest_dir: Path,
    *,
    today: date | None = None,
    opener: Opener = https_open,
) -> GuidanceIngestResult:
    """Download the catalog JSON, parse it, and write the frozen manifest and meta.

    The fetch date is UTC today on first freeze; later runs reuse the frozen date and
    verify the download against the pinned sha256 before writing anything.
    """
    previous = _existing_meta(manifest_dir)
    fetch_date = previous.fetch_date if previous else (today or datetime.now(UTC).date())
    manifest_path, meta_path = catalog_paths(manifest_dir, fetch_date)
    raw_path = raw_dir / "fda-guidance" / f"search-for-guidance-{fetch_date.isoformat()}.json"

    got = download(
        CATALOG_URL,
        raw_path,
        expected_sha256=previous.source_sha256 if previous else None,
        opener=opener,
    )
    records, without_link = parse_catalog(raw_path.read_bytes())
    manifest_text = to_jsonl(records)
    manifest_sha = sha256_text(manifest_text)
    guard_frozen(
        previous.manifest_sha256 if previous else None,
        manifest_sha,
        meta_path,
        "FDA guidance catalog",
    )
    meta = previous or GuidanceCatalogMeta(
        source="fda_guidance_catalog",
        url=CATALOG_URL,
        fetch_date=fetch_date,
        source_sha256=got.sha256,
        source_bytes=got.size,
        downloaded_at=datetime.now(UTC),
        record_count=len(records),
        final_count=sum(r.status == "final" for r in records),
        draft_count=sum(r.status == "draft" for r in records),
        records_without_link=without_link,
        with_pdf_count=sum(r.pdf_url is not None for r in records),
        without_issue_date_count=sum(r.issue_date is None for r in records),
        manifest_sha256=manifest_sha,
    )
    write_snapshot(manifest_path, manifest_text, meta_path, meta)
    return GuidanceIngestResult(meta, records)
