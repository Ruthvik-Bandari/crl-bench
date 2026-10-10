from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import IO

import pytest

from crl_bench.hashing import sha256_bytes
from crl_bench.ingest import pdfs
from crl_bench.ingest.download import Opener
from crl_bench.ingest.pdfs import ARCHIVE_URLS, ingest_pdfs, load_pdf_records, pdf_manifest_paths
from crl_bench.ingest.snapshot import SnapshotError
from crl_bench.io import write_jsonl
from crl_bench.schemas import LetterRecord, PdfRecord, SnapshotMeta, SourceArchive

EXPORT = date(2026, 10, 5)
A_URL = ARCHIVE_URLS[SourceArchive.APPROVED]
U_URL = ARCHIVE_URLS[SourceArchive.UNAPPROVED]


def letter(letter_id: str, archive: SourceArchive, file_name: str) -> LetterRecord:
    return LetterRecord(
        letter_id=letter_id,
        source_archive=archive,
        source_file_name=file_name,
        letter_date=None,
        letter_type=None,
        application_numbers=[],
        application_type=None,
        company_name=None,
        family_id=f"fam-{letter_id}",
        text_sha256=None,
        text_chars=0,
    )


LETTERS = [
    letter("l-b", SourceArchive.APPROVED, "multi.pdf"),
    letter("l-a", SourceArchive.APPROVED, "multi.pdf"),
    letter("l-c", SourceArchive.APPROVED, "single.pdf"),
    letter("l-d", SourceArchive.UNAPPROVED, "u.pdf"),
    letter("l-e", SourceArchive.UNAPPROVED, "Under Review for Release"),
]


def make_zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


APPROVED_ZIP = make_zip(
    {
        "approved/": b"",
        "approved/multi.pdf": b"%PDF multi",
        "single.pdf": b"%PDF single",
        "a/../../evil.pdf": b"%PDF evil",
        "readme.txt": b"hi",
    }
)
UNAPPROVED_ZIP = make_zip({"u.pdf": b"%PDF u"})


def fake_web(routes: dict[str, bytes], calls: list[str]) -> Opener:
    @contextmanager
    def _open(url: str) -> Iterator[IO[bytes]]:
        calls.append(url)
        yield io.BytesIO(routes[url])

    return _open


def web(calls: list[str] | None = None, approved: bytes = APPROVED_ZIP) -> Opener:
    return fake_web({A_URL: approved, U_URL: UNAPPROVED_ZIP}, [] if calls is None else calls)


def seed_letters(manifests: Path, letters: list[LetterRecord] = LETTERS) -> None:
    path = manifests / f"openfda-crl-{EXPORT}.jsonl"
    write_jsonl(path, letters)
    meta = SnapshotMeta(
        source="openfda_crl",
        export_date=EXPORT,
        url="https://download.open.fda.gov/x.zip",
        archive_sha256="0" * 64,
        archive_bytes=1,
        downloaded_at=datetime(2026, 10, 7, tzinfo=UTC),
        record_count=len(letters),
        included_count=len(letters),
        manifest_sha256=sha256_bytes(path.read_bytes()),
    )
    (manifests / f"openfda-crl-{EXPORT}.meta.json").write_text(meta.model_dump_json())


@pytest.fixture
def dirs(tmp_path: Path) -> tuple[Path, Path]:
    raw, manifests = tmp_path / "raw", tmp_path / "manifests"
    manifests.mkdir()
    seed_letters(manifests)
    return raw, manifests


def test_mapping_counts_and_storage_by_hash(dirs: tuple[Path, Path]) -> None:
    raw, manifests = dirs
    result = ingest_pdfs(raw, manifests, EXPORT, opener=web())
    by_name = {r.file_name: r for r in result.records}
    assert by_name["multi.pdf"].letter_ids == ["l-a", "l-b"]
    assert by_name["single.pdf"].letter_ids == ["l-c"]
    assert by_name["evil.pdf"].letter_ids == []
    assert by_name["u.pdf"].source_archive is SourceArchive.UNAPPROVED
    assert result.letters_without_pdf == 1  # the placeholder
    assert result.meta.record_count == 4
    approved, unapproved = result.meta.archives
    assert (approved.member_count, approved.non_pdf_members) == (4, 1)  # directory skipped
    assert (unapproved.member_count, unapproved.non_pdf_members) == (1, 0)

    manifest_path, meta_path = pdf_manifest_paths(manifests, EXPORT)
    rows = [json.loads(line) for line in manifest_path.read_text().splitlines()]
    keys = [(r["source_archive"], r["file_name"]) for r in rows]
    assert keys == sorted(keys)
    assert meta_path.is_file()
    stored = raw / "openfda-crl-pdfs" / "approved" / f"{sha256_bytes(b'%PDF multi')}.pdf"
    assert stored.read_bytes() == b"%PDF multi"


def test_nested_path_member_is_stored_only_by_sha(dirs: tuple[Path, Path], tmp_path: Path) -> None:
    raw, manifests = dirs
    ingest_pdfs(raw, manifests, EXPORT, opener=web())
    names = {p.name for p in tmp_path.rglob("*") if p.is_file()}
    assert "evil.pdf" not in names
    assert f"{sha256_bytes(b'%PDF evil')}.pdf" in names
    for p in tmp_path.rglob("*.pdf"):
        assert p.parent.parent == raw / "openfda-crl-pdfs"  # nothing outside the raw dir


def test_oversize_member_is_refused(
    dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    raw, manifests = dirs
    monkeypatch.setattr(pdfs, "MAX_MEMBER_BYTES", 8)
    with pytest.raises(SnapshotError, match="exceeds"):
        ingest_pdfs(raw, manifests, EXPORT, opener=web())
    assert not (manifests / f"openfda-crl-pdfs-{EXPORT}.jsonl").exists()
    assert not list(raw.rglob("*.pdf"))


def test_duplicate_basenames_are_refused(dirs: tuple[Path, Path]) -> None:
    raw, manifests = dirs
    dup = make_zip({"x/a.pdf": b"%PDF 1", "y/a.pdf": b"%PDF 2"})
    with pytest.raises(SnapshotError, match="duplicate PDF name"):
        ingest_pdfs(raw, manifests, EXPORT, opener=web(approved=dup))


def test_idempotent_rerun_reuses_downloads_and_files(dirs: tuple[Path, Path]) -> None:
    raw, manifests = dirs
    first = ingest_pdfs(raw, manifests, EXPORT, opener=web())
    manifest_path, meta_path = pdf_manifest_paths(manifests, EXPORT)
    before = (manifest_path.read_bytes(), meta_path.read_bytes())
    calls: list[str] = []
    second = ingest_pdfs(raw, manifests, EXPORT, opener=web(calls))
    assert calls == []  # both archives reused after hash check
    assert (manifest_path.read_bytes(), meta_path.read_bytes()) == before
    assert second.meta.downloaded_at == first.meta.downloaded_at


def test_frozen_manifest_change_is_refused_before_writing(dirs: tuple[Path, Path]) -> None:
    raw, manifests = dirs
    ingest_pdfs(raw, manifests, EXPORT, opener=web())
    manifest_path, meta_path = pdf_manifest_paths(manifests, EXPORT)
    frozen = json.loads(meta_path.read_text())
    frozen["manifest_sha256"] = "0" * 64
    meta_path.write_text(json.dumps(frozen))
    for pdf in raw.rglob("*.pdf"):
        pdf.unlink()
    before = (manifest_path.read_bytes(), meta_path.read_bytes())
    with pytest.raises(SnapshotError, match="Re-freeze"):
        ingest_pdfs(raw, manifests, EXPORT, opener=web())
    assert (manifest_path.read_bytes(), meta_path.read_bytes()) == before
    assert not list(raw.rglob("*.pdf"))  # no PDF written either


def test_letters_manifest_hash_mismatch_is_refused(dirs: tuple[Path, Path]) -> None:
    raw, manifests = dirs
    (manifests / f"openfda-crl-{EXPORT}.jsonl").write_text("")
    with pytest.raises(SnapshotError, match="does not match its meta"):
        ingest_pdfs(raw, manifests, EXPORT, opener=web())


def test_pdf_record_round_trips() -> None:
    record = PdfRecord(
        file_name="a.pdf",
        source_archive=SourceArchive.APPROVED,
        member_sha256="a" * 64,
        bytes=1,
        letter_ids=[],
    )
    assert PdfRecord.model_validate_json(record.model_dump_json()) == record


def test_forged_header_sizes_cannot_bypass_archive_cap(
    dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    raw, manifests = dirs
    real = pdfs._pdf_members
    monkeypatch.setattr(pdfs, "MAX_ARCHIVE_BYTES", 10**9)  # header pre-check sees a small total
    monkeypatch.setattr(pdfs, "_pdf_members", real)
    monkeypatch.setattr(
        pdfs,
        "_pdf_members",
        lambda zf: (real(zf), monkeypatch.setattr(pdfs, "MAX_ARCHIVE_BYTES", 20))[0],
    )  # then the cap drops, as if headers had lied about sizes
    with pytest.raises(SnapshotError, match="archive exceeds"):
        ingest_pdfs(raw, manifests, EXPORT, opener=web())
    assert not list(raw.rglob("*.pdf"))
    assert not pdf_manifest_paths(manifests, EXPORT)[0].exists()


def test_header_total_over_cap_is_refused_early(
    dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    raw, manifests = dirs
    monkeypatch.setattr(pdfs, "MAX_ARCHIVE_BYTES", 20)
    with pytest.raises(SnapshotError, match="exceeds"):
        ingest_pdfs(raw, manifests, EXPORT, opener=web())
    assert not list(raw.rglob("*.pdf"))


def test_changed_bytes_between_passes_are_refused(
    dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    raw, manifests = dirs
    real = pdfs._read_member
    calls = {"n": 0}

    def flaky(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> bytes:
        calls["n"] += 1
        data = real(zf, info)
        return data if calls["n"] <= 4 else data + b"x"  # 4 PDFs in first pass

    monkeypatch.setattr(pdfs, "_read_member", flaky)
    with pytest.raises(SnapshotError, match="changed between read passes"):
        ingest_pdfs(raw, manifests, EXPORT, opener=web())
    assert not list(raw.rglob("*.pdf"))


def test_corrupted_stored_pdf_is_rewritten(dirs: tuple[Path, Path]) -> None:
    raw, manifests = dirs
    ingest_pdfs(raw, manifests, EXPORT, opener=web())
    stored = raw / "openfda-crl-pdfs" / "approved" / f"{sha256_bytes(b'%PDF multi')}.pdf"
    stored.write_bytes(b"corrupt")
    ingest_pdfs(raw, manifests, EXPORT, opener=web())
    assert stored.read_bytes() == b"%PDF multi"


def test_changed_letters_manifest_is_refused_for_frozen_snapshot(dirs: tuple[Path, Path]) -> None:
    raw, manifests = dirs
    ingest_pdfs(raw, manifests, EXPORT, opener=web())
    seed_letters(manifests, [*LETTERS, letter("l-z", SourceArchive.APPROVED, "zzz.pdf")])
    with pytest.raises(SnapshotError, match="letters manifest changed"):
        ingest_pdfs(raw, manifests, EXPORT, opener=web())


def test_load_pdf_records_verifies_manifest_hash(dirs: tuple[Path, Path]) -> None:
    raw, manifests = dirs
    result = ingest_pdfs(raw, manifests, EXPORT, opener=web())
    assert load_pdf_records(manifests, EXPORT) == result.records
    manifest_path, _ = pdf_manifest_paths(manifests, EXPORT)
    manifest_path.write_text(manifest_path.read_text("utf-8") + "\n", "utf-8")
    with pytest.raises(SnapshotError, match="does not match its meta"):
        load_pdf_records(manifests, EXPORT)
