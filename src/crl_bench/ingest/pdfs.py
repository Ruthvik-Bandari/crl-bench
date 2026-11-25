"""openFDA Complete Response Letter PDF archives.

Each archive is downloaded once, every ``.pdf`` member is stored as
``<archive>/<member sha256>.pdf`` (zip member paths are never used on disk), and a
text-free manifest maps each PDF to the letters that came from it. One PDF can hold
several letters, so ``letter_ids`` is a list.
"""

from __future__ import annotations

import zipfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

from crl_bench.hashing import sha256_bytes, sha256_file, sha256_text
from crl_bench.ingest.download import Opener, download, https_open
from crl_bench.ingest.openfda import manifest_paths
from crl_bench.ingest.snapshot import SnapshotError, guard_frozen, to_jsonl, write_snapshot
from crl_bench.io import atomic_write_bytes
from crl_bench.schemas import (
    LetterRecord,
    PdfArchiveInfo,
    PdfRecord,
    PdfSnapshotMeta,
    SnapshotMeta,
    SourceArchive,
)

ARCHIVE_URLS: dict[SourceArchive, str] = {
    SourceArchive.APPROVED: "https://download.open.fda.gov/approved_CRLs.zip",
    SourceArchive.UNAPPROVED: "https://download.open.fda.gov/unapproved_CRLs.zip",
}
MAX_MEMBER_BYTES = 100 * 1024 * 1024
MAX_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024
_READ_CHUNK = 1 << 20


@dataclass(frozen=True, slots=True)
class PdfIngestResult:
    meta: PdfSnapshotMeta
    records: list[PdfRecord]
    letters_without_pdf: int


def pdf_manifest_paths(manifest_dir: Path, letters_export: date) -> tuple[Path, Path]:
    stem = f"openfda-crl-pdfs-{letters_export.isoformat()}"
    return manifest_dir / f"{stem}.jsonl", manifest_dir / f"{stem}.meta.json"


def _read_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> bytes:
    """Read one member, capped by what is actually decompressed (headers can lie)."""
    with zf.open(info) as fh:
        data = fh.read(MAX_MEMBER_BYTES + 1)
    if len(data) > MAX_MEMBER_BYTES:
        raise SnapshotError(f"{info.filename!r}: member exceeds {MAX_MEMBER_BYTES} bytes")
    if not data:
        raise SnapshotError(f"{info.filename!r}: empty PDF member")
    return data


def _pdf_members(zf: zipfile.ZipFile) -> tuple[list[zipfile.ZipInfo], int]:
    """Return (PDF members, count of non-directory, non-PDF members)."""
    pdfs, non_pdf = [], 0
    for info in zf.infolist():
        if info.filename.endswith("/"):
            continue
        if info.filename.lower().endswith(".pdf"):
            pdfs.append(info)
        else:
            non_pdf += 1
    if sum(info.file_size for info in pdfs) > MAX_ARCHIVE_BYTES:
        raise SnapshotError(f"archive exceeds {MAX_ARCHIVE_BYTES} uncompressed bytes")
    return pdfs, non_pdf


def _load_letters_manifest(
    manifest_dir: Path, letters_export: date
) -> tuple[list[LetterRecord], str]:
    manifest_path, meta_path = manifest_paths(manifest_dir, letters_export)
    if not manifest_path.is_file() or not meta_path.is_file():
        raise SnapshotError(
            f"letters manifest for {letters_export} not found; run `ingest openfda`"
        )
    manifest_bytes = manifest_path.read_bytes()
    sha = sha256_bytes(manifest_bytes)
    frozen = SnapshotMeta.model_validate_json(meta_path.read_text("utf-8")).manifest_sha256
    if sha != frozen:
        raise SnapshotError(
            f"letters manifest sha256 {sha[:12]} does not match its meta ({frozen[:12]})"
        )
    letters = [
        LetterRecord.model_validate_json(line)
        for line in manifest_bytes.decode("utf-8").splitlines()
    ]
    return letters, sha


def load_pdf_records(manifest_dir: Path, letters_export: date) -> list[PdfRecord]:
    """Load the frozen PDF manifest, verifying its sha256 against the meta."""
    manifest_path, meta_path = pdf_manifest_paths(manifest_dir, letters_export)
    if not manifest_path.is_file() or not meta_path.is_file():
        raise SnapshotError(f"PDF manifest for {letters_export} not found; run `ingest pdfs`")
    manifest_bytes = manifest_path.read_bytes()
    sha = sha256_bytes(manifest_bytes)
    frozen = PdfSnapshotMeta.model_validate_json(meta_path.read_text("utf-8")).manifest_sha256
    if sha != frozen:
        raise SnapshotError(
            f"PDF manifest sha256 {sha[:12]} does not match its meta ({frozen[:12]})"
        )
    return [
        PdfRecord.model_validate_json(line) for line in manifest_bytes.decode("utf-8").splitlines()
    ]


def ingest_pdfs(
    raw_dir: Path,
    manifest_dir: Path,
    letters_export: date,
    *,
    opener: Opener = https_open,
) -> PdfIngestResult:
    """Download both PDF archives, store PDFs by hash, and write the frozen manifest.

    Nothing under ``raw_dir`` is touched by the extraction step until the new manifest has
    passed the frozen-manifest guard.
    """
    letters, letters_sha = _load_letters_manifest(manifest_dir, letters_export)
    manifest_path, meta_path = pdf_manifest_paths(manifest_dir, letters_export)
    previous = (
        PdfSnapshotMeta.model_validate_json(meta_path.read_text("utf-8"))
        if meta_path.is_file()
        else None
    )
    frozen = {a.source_archive: a for a in previous.archives} if previous else {}

    letter_ids: dict[tuple[SourceArchive, str], list[str]] = defaultdict(list)
    for letter in letters:
        letter_ids[(letter.source_archive, letter.source_file_name)].append(letter.letter_id)

    root = raw_dir / "openfda-crl-pdfs"
    infos: list[PdfArchiveInfo] = []
    records: list[PdfRecord] = []
    pending: dict[Path, list[tuple[Path, zipfile.ZipInfo]]] = {}  # zip -> (target pdf, member)
    seen: set[tuple[SourceArchive, str]] = set()
    for archive, url in ARCHIVE_URLS.items():
        zip_path = root / archive.value / PurePosixPath(urlparse(url).path).name
        expected = frozen[archive].archive_sha256 if archive in frozen else None
        got = download(url, zip_path, expected_sha256=expected, opener=opener)
        with zipfile.ZipFile(got.path) as zf:
            members, non_pdf = _pdf_members(zf)
            total = 0
            for info in members:
                name = PurePosixPath(info.filename).name
                if not name:
                    raise SnapshotError(f"{info.filename!r}: member has no file name")
                if (archive, name) in seen:
                    raise SnapshotError(f"duplicate PDF name {name!r} in {archive.value} archive")
                seen.add((archive, name))
                data = _read_member(zf, info)
                total += len(data)
                if total > MAX_ARCHIVE_BYTES:
                    raise SnapshotError(
                        f"{archive.value} archive exceeds {MAX_ARCHIVE_BYTES} bytes"
                    )
                sha = sha256_bytes(data)
                records.append(
                    PdfRecord(
                        file_name=name,
                        source_archive=archive,
                        member_sha256=sha,
                        bytes=len(data),
                        letter_ids=sorted(letter_ids.get((archive, name), [])),
                    )
                )
                pending.setdefault(got.path, []).append((root / archive.value / f"{sha}.pdf", info))
        infos.append(
            PdfArchiveInfo(
                source_archive=archive,
                url=url,
                archive_sha256=got.sha256,
                archive_bytes=got.size,
                member_count=len(members) + non_pdf,
                non_pdf_members=non_pdf,
            )
        )

    records.sort(key=lambda r: (r.source_archive.value, r.file_name))
    manifest_text = to_jsonl(records)
    manifest_sha = sha256_text(manifest_text)
    if previous is not None and previous.letters_manifest_sha256 != letters_sha:
        raise SnapshotError("letters manifest changed since the PDF snapshot was frozen")
    guard_frozen(
        previous.manifest_sha256 if previous else None,
        manifest_sha,
        meta_path,
        f"PDF snapshot for letters export {letters_export}",
    )

    for zip_path, items in pending.items():
        with zipfile.ZipFile(zip_path) as zf:
            for target, info in items:
                if target.is_file() and sha256_file(target) == target.stem:
                    continue
                data = _read_member(zf, info)
                if sha256_bytes(data) != target.stem:
                    raise SnapshotError(f"{info.filename!r}: bytes changed between read passes")
                atomic_write_bytes(target, data)

    meta = previous or PdfSnapshotMeta(
        source="openfda_crl_pdfs",
        letters_export_date=letters_export,
        letters_manifest_sha256=letters_sha,
        archives=infos,
        downloaded_at=datetime.now(UTC),
        record_count=len(records),
        manifest_sha256=manifest_sha,
    )
    write_snapshot(manifest_path, manifest_text, meta_path, meta)
    with_pdf = {(r.source_archive, r.file_name) for r in records}
    without = sum((le.source_archive, le.source_file_name) not in with_pdf for le in letters)
    return PdfIngestResult(meta, records, without)
