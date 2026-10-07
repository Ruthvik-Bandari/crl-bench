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

from crl_bench.hashing import sha256_text
from crl_bench.ingest.download import Opener, download, fetch_bytes, https_open
from crl_bench.io import atomic_write_text, write_jsonl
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
# Heuristic for letters with no ``letter_type``: before Aug 2008 FDA issued "approvable" and
# "not approvable" letters (the pre-CRL equivalent), so those count as CRLs. Only the header
# region is searched so an approval that merely quotes "complete response" is not included.
_HEADER_CHARS = 2000
_CRL_TEXT_RE = re.compile(r"COMPLETE\s+RESPONSE|NOT\s+APPROVABLE|APPROVABLE", re.IGNORECASE)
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


class _LetterRow(LetterRecord):
    """Raw-store row: manifest fields plus the letter text."""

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


def normalize_application_number(raw: str) -> str:
    """``'BL 125713'`` -> ``'BLA 125713'``. Unrecognized formats are returned tidied."""
    tidy = " ".join(raw.upper().split())
    match = _APP_RE.fullmatch(tidy)
    if match is None:
        return tidy
    prefix = "BLA" if match[1] == "BL" else match[1]
    return f"{prefix} {match[2]}"


def parse_letter_date(raw: str | None) -> date | None:
    if not raw:
        return None
    try:
        return datetime.strptime(raw, "%m/%d/%Y").replace(tzinfo=UTC).date()
    except ValueError:
        return None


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
        is_crl = _CRL_TEXT_RE.search(text[:_HEADER_CHARS]) is not None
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


def build_letters(raw_records: Sequence[Mapping[str, Any]]) -> list[Letter]:
    """Normalize raw openFDA records into letters with stable IDs and families."""
    drafts: list[dict[str, Any]] = []
    for raw in raw_records:
        status = raw.get("approval_status")
        if status not in _STATUS:
            raise SnapshotError(f"unknown approval_status {status!r} in {raw.get('file_name')!r}")
        file_name = str(raw.get("file_name") or "").strip() or "unnamed"
        text = raw.get("text") or ""
        raw_apps = raw.get("application_number") or []
        apps = sorted({normalize_application_number(a) for a in raw_apps})
        letter_date = parse_letter_date(raw.get("letter_date"))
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
    write_jsonl(
        snap_dir / "letters.jsonl",
        (_LetterRow(**letter.record.model_dump(), text=letter.text) for letter in letters),
    )
    write_jsonl(manifest_path, (letter.record for letter in letters))

    included = sum(letter.record.exclusion is None for letter in letters)
    if previous and (previous.record_count, previous.included_count) != (len(letters), included):
        raise SnapshotError(
            f"classification changed for frozen export {partition.export_date}: "
            f"meta has {previous.record_count}/{previous.included_count} records/included, "
            f"rebuilt {len(letters)}/{included}; re-freeze the snapshot deliberately"
        )
    meta = previous or SnapshotMeta(
        source="openfda_crl",
        export_date=partition.export_date,
        url=partition.url,
        archive_sha256=got.sha256,
        archive_bytes=got.size,
        downloaded_at=datetime.now(UTC),
        record_count=len(letters),
        included_count=included,
    )
    atomic_write_text(meta_path, meta.model_dump_json(indent=2) + "\n")
    return meta
