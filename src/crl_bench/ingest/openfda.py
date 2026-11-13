"""openFDA Complete Response Letter snapshots.

Source: https://open.fda.gov/apis/transparency/completeresponseletters/

Quirks handled here, all observed in the 2026-10-05 export (458 records):

* One PDF can hold several letters, and two letters share a file name *and* date, so IDs
  are built from application number + date, with a deterministic suffix on collision.
* Optional keys are sometimes absent rather than null.
* ``BL`` is used as an alias for ``BLA``.
* Some records are not CRLs (tentative approvals, a refusal to file, a rescission) and
  one is an "Under Review for Release" placeholder with no text. They stay in the
  manifest with an exclusion reason.
* A letter can cover up to four applications; families are the connected components of
  letters that share an application number.
"""

from __future__ import annotations

import json
import re
import zipfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict

from crl_bench.hashing import sha256_text
from crl_bench.ingest.download import Opener, download, fetch_bytes, https_open
from crl_bench.io import atomic_write_text
from crl_bench.schemas import (
    ApplicationType,
    ExclusionReason,
    LetterRecord,
    SnapshotMeta,
    SourceArchive,
)

DOWNLOAD_INDEX_URL = "https://api.fda.gov/download.json"
MAX_JSON_BYTES = 256 * 1024 * 1024  # zip-bomb guard; the real file is ~5 MB

_APP_RE = re.compile(r"^(NDA|BLA|BL)\s*(\d{4,7})$")
# Heuristic for letters with no ``letter_type``. Only the header region (first 2000 chars)
# is searched, and it needs a standalone "COMPLETE RESPONSE" line, or "the application is
# (not) approvable": before Aug 2008 FDA issued approvable / not-approvable letters, the
# pre-CRL equivalent. A letter that merely quotes an earlier "complete response" is not a CRL.
_HEADER_CHARS = 2000
_CRL_HEADER_LINE_RE = re.compile(r"^\s*COMPLETE\s+RESPONSE\s*$", re.IGNORECASE | re.MULTILINE)
_APPROVABLE_RE = re.compile(r"application\s+is\s+(not\s+)?approvable", re.IGNORECASE)
_STATUS = {"Approved": SourceArchive.APPROVED, "Unapproved": SourceArchive.UNAPPROVED}


class SnapshotError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Partition:
    export_date: date
    url: str
    records: int


@dataclass(frozen=True, slots=True)
class Letter:
    record: LetterRecord
    text: str


class LetterRow(LetterRecord):
    """Raw-store row: manifest fields plus the letter text (kept byte-exact)."""

    model_config = ConfigDict(str_strip_whitespace=False)

    text: str


def resolve_partition(index: Mapping[str, Any]) -> Partition:
    try:
        crl = index["results"]["transparency"]["crl"]
        parts = crl["partitions"]
        export_date = date.fromisoformat(crl["export_date"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SnapshotError(f"download index has no usable transparency/crl entry: {exc}") from exc
    if len(parts) != 1:
        raise SnapshotError(f"expected 1 CRL partition, found {len(parts)}; update the reader")
    return Partition(export_date, parts[0]["file"], int(parts[0]["records"]))


def read_archive(path: Path) -> list[dict[str, Any]]:
    """Load records from the openFDA zip without extracting anything to disk."""
    with zipfile.ZipFile(path) as zf:
        members = [m for m in zf.infolist() if m.filename.endswith(".json")]
        if len(members) != 1:
            raise SnapshotError(f"{path.name}: expected 1 JSON member, found {len(members)}")
        if members[0].file_size > MAX_JSON_BYTES:
            raise SnapshotError(f"{path.name}: JSON member too large ({members[0].file_size} B)")
        payload = json.loads(zf.read(members[0]))
    results = payload.get("results")
    total = payload.get("meta", {}).get("results", {}).get("total")
    if not isinstance(results, list):
        raise SnapshotError(f"{path.name}: 'results' is not a list")
    if total is not None and total != len(results):
        raise SnapshotError(f"{path.name}: meta says {total} records, found {len(results)}")
    return results


def split_application_number(raw: str) -> tuple[str, str | None]:
    """``'BL 125713/s-05'`` -> ``('BLA 125713', 'BLA 125713/S-05')``; no qualifier -> ``None``."""
    base_raw, _, qualifier = raw.partition("/")
    base = normalize_application_number(base_raw)
    qualifier = " ".join(qualifier.upper().split())
    return base, (f"{base}/{qualifier}" if qualifier else None)


def normalize_application_number(raw: str) -> str:
    """``'BL 125713'`` -> ``'BLA 125713'``. Unrecognized formats are returned tidied."""
    tidy = " ".join(raw.upper().split())
    match = _APP_RE.fullmatch(tidy)
    if match is None:
        return tidy
    prefix = "BLA" if match[1] == "BL" else match[1]
    return f"{prefix} {match[2]}"


def parse_letter_date(raw: str | None, file_name: str = "?") -> date | None:
    """Missing/empty -> ``None``; present but not MM/DD/YYYY -> ``SnapshotError``."""
    if not raw or not raw.strip():
        return None
    try:
        return datetime.strptime(raw.strip(), "%m/%d/%Y").replace(tzinfo=UTC).date()
    except ValueError as exc:
        raise SnapshotError(f"unparseable letter_date {raw!r} in {file_name!r}") from exc


def _application_type(apps: Sequence[str]) -> ApplicationType | None:
    types = {app.split()[0] for app in apps}
    if len(types) == 1 and (only := types.pop()) in ApplicationType.__members__:
        return ApplicationType(only)
    return None


def _compact(app: str) -> str:
    return re.sub(r"[^a-z0-9]", "", app.lower())


def _exclusion(file_name: str, letter_type: str | None, text: str) -> ExclusionReason | None:
    if not text.strip():
        if not file_name.lower().endswith(".pdf"):
            return ExclusionReason.PLACEHOLDER
        return ExclusionReason.NO_TEXT
    if letter_type is not None:
        is_crl = letter_type.strip().upper() == "COMPLETE RESPONSE"
    else:
        header = text[:_HEADER_CHARS]
        is_crl = bool(_CRL_HEADER_LINE_RE.search(header) or _APPROVABLE_RE.search(header))
    return None if is_crl else ExclusionReason.NOT_COMPLETE_RESPONSE


def _families(apps_by_index: Sequence[Sequence[str]], ids: Sequence[str]) -> list[str]:
    """Union-find over shared application numbers. Family id = smallest member app."""
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        while parent.setdefault(node, node) != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for apps in apps_by_index:
        for app in apps[1:]:
            a, b = find(apps[0]), find(app)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return [
        f"fam-{_compact(find(apps[0]))}" if apps else f"fam-{letter_id}"
        for apps, letter_id in zip(apps_by_index, ids, strict=True)
    ]


def _mark_duplicates(drafts: list[dict[str, Any]], ids: Sequence[str]) -> None:
    """Among included letters, keep the first of each identical text; mark the rest."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, draft in enumerate(drafts):
        if draft["exclusion"] is None:
            groups[draft["text_sha256"]].append(i)
    for members in groups.values():
        keep, *rest = sorted(members, key=lambda i: (drafts[i]["source_file_name"], ids[i]))
        for i in rest:
            drafts[i]["exclusion"] = ExclusionReason.DUPLICATE
            drafts[i]["duplicate_of"] = ids[keep]


def build_letters(raw_records: Sequence[Mapping[str, Any]]) -> list[Letter]:
    """Normalize raw openFDA records into letters with stable IDs and families."""
    drafts: list[dict[str, Any]] = []
    for raw in raw_records:
        status = raw.get("approval_status")
        if status not in _STATUS:
            raise SnapshotError(f"unknown approval_status {status!r} in {raw.get('file_name')!r}")
        file_name = str(raw.get("file_name") or "").strip() or "unnamed"
        text = raw.get("text") or ""
        parts = [split_application_number(a) for a in raw.get("application_number") or []]
        if any(not base and q for base, q in parts):
            raise SnapshotError(f"application_number without a base number in {file_name!r}")
        parts = [(base, q) for base, q in parts if base]  # blank entries carry nothing
        apps = sorted({base for base, _ in parts})
        qualifiers = sorted({q for _, q in parts if q})
        letter_date = parse_letter_date(raw.get("letter_date"), file_name)
        stem = _compact(PurePosixPath(file_name).stem)[:40] or "unnamed"
        base = f"crl-{_compact(apps[0]) if apps else stem}-"
        base += letter_date.strftime("%Y%m%d") if letter_date else "undated"
        drafts.append(
            {
                "base": base,
                "source_archive": _STATUS[status],
                "source_file_name": file_name,
                "letter_date": letter_date,
                "letter_type": raw.get("letter_type"),
                "application_numbers": apps,
                "application_qualifiers": qualifiers,
                "application_type": _application_type(apps),
                "company_name": raw.get("company_name"),
                "text": text,
                "text_sha256": sha256_text(text) if text else None,
                "text_chars": len(text),
                "exclusion": _exclusion(file_name, raw.get("letter_type"), text),
            }
        )

    by_base: dict[str, list[int]] = defaultdict(list)
    for i, draft in enumerate(drafts):
        by_base[draft["base"]].append(i)
    ids = [""] * len(drafts)
    for base, members in by_base.items():
        if len(members) == 1:
            ids[members[0]] = base
            continue
        ordered = sorted(
            members,
            key=lambda i: (drafts[i]["text_sha256"] or "", drafts[i]["source_file_name"]),
        )
        for n, i in enumerate(ordered, start=1):
            ids[i] = f"{base}-{n}"

    _mark_duplicates(drafts, ids)
    families = _families([d["application_numbers"] for d in drafts], ids)
    letters = []
    for draft, letter_id, family_id in zip(drafts, ids, families, strict=True):
        text = draft.pop("text")
        draft.pop("base")
        record = LetterRecord(letter_id=letter_id, family_id=family_id, **draft)
        letters.append(Letter(record, text))
    return sorted(letters, key=lambda letter: letter.record.letter_id)


def manifest_paths(manifest_dir: Path, export_date: date) -> tuple[Path, Path]:
    stem = f"openfda-crl-{export_date.isoformat()}"
    return manifest_dir / f"{stem}.jsonl", manifest_dir / f"{stem}.meta.json"


def _jsonl(rows: Sequence[BaseModel]) -> str:
    return "".join(row.model_dump_json() + "\n" for row in rows)


def load_letters(snap_dir: Path) -> list[Letter]:
    """Read ``letters.jsonl`` back, verifying every text against its recorded sha256."""
    letters = []
    for line in (snap_dir / "letters.jsonl").read_text("utf-8").splitlines():
        row = LetterRow.model_validate_json(line)
        actual = sha256_text(row.text) if row.text else None
        if actual != row.text_sha256:
            raise SnapshotError(f"{row.letter_id}: text does not match its recorded sha256")
        letters.append(Letter(LetterRecord(**row.model_dump(exclude={"text"})), row.text))
    return letters


def ingest_snapshot(
    raw_dir: Path, manifest_dir: Path, *, opener: Opener = https_open
) -> SnapshotMeta:
    """Download the current openFDA CRL export and write its manifest.

    Re-running against the same export is idempotent. If FDA republishes different bytes
    under an export date we already froze, this fails instead of overwriting.
    """
    partition = resolve_partition(json.loads(fetch_bytes(DOWNLOAD_INDEX_URL, opener)))
    manifest_path, meta_path = manifest_paths(manifest_dir, partition.export_date)
    previous = (
        SnapshotMeta.model_validate_json(meta_path.read_text("utf-8"))
        if meta_path.is_file()
        else None
    )

    snap_dir = raw_dir / "openfda-crl" / partition.export_date.isoformat()
    archive = snap_dir / PurePosixPath(urlparse(partition.url).path).name
    got = download(
        partition.url,
        archive,
        expected_sha256=previous.archive_sha256 if previous else None,
        opener=opener,
    )

    letters = build_letters(read_archive(got.path))
    manifest_text = _jsonl([letter.record for letter in letters])
    manifest_sha = sha256_text(manifest_text)
    if previous and previous.manifest_sha256 != manifest_sha:
        raise SnapshotError(
            f"classification or IDs changed for frozen export {partition.export_date} "
            f"(manifest sha256 {manifest_sha[:12]} != frozen {previous.manifest_sha256[:12]}); "
            f"nothing was written. Re-freeze deliberately by deleting {meta_path.name}"
        )
    rows = [LetterRow(**letter.record.model_dump(), text=letter.text) for letter in letters]
    atomic_write_text(snap_dir / "letters.jsonl", _jsonl(rows))
    atomic_write_text(manifest_path, manifest_text)

    meta = previous or SnapshotMeta(
        source="openfda_crl",
        export_date=partition.export_date,
        url=partition.url,
        archive_sha256=got.sha256,
        archive_bytes=got.size,
        downloaded_at=datetime.now(UTC),
        record_count=len(letters),
        included_count=sum(letter.record.exclusion is None for letter in letters),
        manifest_sha256=manifest_sha,
    )
    atomic_write_text(meta_path, meta.model_dump_json(indent=2) + "\n")
    return meta
