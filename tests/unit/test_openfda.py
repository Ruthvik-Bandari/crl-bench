from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import IO, Any

import pytest

from crl_bench.ingest.download import DownloadError, Opener
from crl_bench.ingest.openfda import (
    DOWNLOAD_INDEX_URL,
    SnapshotError,
    build_letters,
    ingest_snapshot,
    load_letters,
    manifest_paths,
    normalize_application_number,
    read_archive,
    resolve_partition,
)
from crl_bench.schemas import ApplicationType, ExclusionReason, LetterRecord, SourceArchive

ZIP_URL = "https://download.open.fda.gov/transparency/crl/transparency-crl-0001-of-0001.json.zip"
CRL_TEXT = "DEPARTMENT OF HEALTH AND HUMAN SERVICES\nCOMPLETE RESPONSE\n(b) (4) was not adequate."


def rec(**fields: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "approval_status": "Approved",
        "file_name": "210875_2020_Orig1s000OtherActionLtrs.pdf",
        "letter_date": "01/29/2019",
        "letter_type": "COMPLETE RESPONSE",
        "application_number": ["NDA 210875"],
        "company_name": "Acme Pharma",
        "text": CRL_TEXT,
    }
    base.update(fields)
    return {k: v for k, v in base.items() if v is not ...}  # ``...`` = key absent


# Each record mirrors a quirk seen in the real 2026-10-05 export.
RECORDS = [
    rec(),
    # same PDF, different letter (resubmission cycle)
    rec(letter_date="06/02/2017", text=CRL_TEXT + " cycle 1"),
    # two letters with identical file name AND date, different applications
    rec(
        file_name="215973,215974Orig1s000OtherActionLtrs.pdf",
        letter_date="02/28/2022",
        application_number=["NDA 215973"],
        text=CRL_TEXT + " A",
    ),
    rec(
        file_name="215973,215974Orig1s000OtherActionLtrs.pdf",
        letter_date="02/28/2022",
        application_number=["NDA 215973"],
        text=CRL_TEXT + " B",
    ),
    # multi-application letter bridging two families; BL alias
    rec(
        approval_status="Unapproved",
        file_name="CRL_BLA761271_20241205.pdf",
        letter_date="12/05/2024",
        application_number=["BL 761271", "NDA 215973"],
        text=CRL_TEXT + " bridge",
    ),
    rec(letter_type="TENTATIVE APPROVAL", application_number=["NDA 204311"]),
    # letter_type missing: inferred from text
    rec(
        letter_type=...,
        application_number=["NDA 021164"],
        file_name="021164Orig1s000.pdf",
        text=CRL_TEXT + " 021164",
    ),
    rec(
        letter_type=...,
        application_number=["NDA 022075"],
        file_name="022075Orig1s000.pdf",
        text="Dear sponsor, we approve...",
    ),
    rec(
        approval_status="Unapproved",
        file_name="Under Review for Release",
        letter_date="03/01/2026",
        letter_type=...,
        application_number=...,
        company_name=...,
        text=...,
    ),
]


def make_zip(records: list[dict[str, Any]], total: int | None = None) -> bytes:
    payload = {
        "meta": {"results": {"total": len(records) if total is None else total}},
        "results": records,
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("transparency-crl-0001-of-0001.json", json.dumps(payload))
    return buf.getvalue()


def index_json(export_date: str = "2026-10-05") -> bytes:
    part = {"file": ZIP_URL, "records": len(RECORDS), "size_mb": "0.01"}
    crl = {"export_date": export_date, "partitions": [part]}
    return json.dumps({"results": {"transparency": {"crl": crl}}}).encode()


def fake_web(routes: dict[str, bytes], calls: list[str]) -> Opener:
    @contextmanager
    def _open(url: str) -> Iterator[IO[bytes]]:
        calls.append(url)
        yield io.BytesIO(routes[url])

    return _open


def by_id(records: list[LetterRecord]) -> dict[str, LetterRecord]:
    return {r.letter_id: r for r in records}


@pytest.fixture
def letters() -> dict[str, LetterRecord]:
    return by_id([letter.record for letter in build_letters(RECORDS)])


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("NDA 210875", "NDA 210875"),
        ("BL 125713", "BLA 125713"),
        ("bla  761271", "BLA 761271"),
        ("NDA021164", "NDA 021164"),
        ("ANDA 12345", "ANDA 12345"),
    ],
)
def test_normalize_application_number(raw: str, expected: str) -> None:
    assert normalize_application_number(raw) == expected


def test_ids_are_unique_and_deterministic() -> None:
    first = [letter.record.letter_id for letter in build_letters(RECORDS)]
    second = [letter.record.letter_id for letter in build_letters(list(reversed(RECORDS)))]
    assert len(set(first)) == len(first)
    assert first == second


def test_same_file_and_date_get_suffixes(letters: dict[str, LetterRecord]) -> None:
    assert "crl-nda215973-20220228" not in letters
    assert {"crl-nda215973-20220228-1", "crl-nda215973-20220228-2"} <= letters.keys()


def test_same_pdf_different_dates_are_separate_letters(letters: dict[str, LetterRecord]) -> None:
    assert {"crl-nda210875-20190129", "crl-nda210875-20170602"} <= letters.keys()


def test_families_join_through_shared_applications(letters: dict[str, LetterRecord]) -> None:
    bridged = letters["crl-bla761271-20241205"]
    assert bridged.application_numbers == ["BLA 761271", "NDA 215973"]
    assert bridged.application_type is None  # mixed NDA/BLA
    assert bridged.family_id == letters["crl-nda215973-20220228-1"].family_id
    assert letters["crl-nda210875-20190129"].family_id == "fam-nda210875"
    assert letters["crl-nda210875-20190129"].application_type is ApplicationType.NDA


def test_exclusions(letters: dict[str, LetterRecord]) -> None:
    excluded = {lid: r.exclusion for lid, r in letters.items() if r.exclusion}
    assert excluded == {
        "crl-nda204311-20190129": ExclusionReason.NOT_COMPLETE_RESPONSE,
        "crl-nda022075-20190129": ExclusionReason.NOT_COMPLETE_RESPONSE,
        "crl-underreviewforrelease-20260301": ExclusionReason.PLACEHOLDER,
    }
    assert letters["crl-nda021164-20190129"].exclusion is None  # inferred from text


def test_placeholder_without_keys_is_handled(letters: dict[str, LetterRecord]) -> None:
    placeholder = letters["crl-underreviewforrelease-20260301"]
    assert placeholder.text_sha256 is None
    assert placeholder.text_chars == 0
    assert placeholder.family_id == "fam-crl-underreviewforrelease-20260301"
    assert placeholder.source_archive is SourceArchive.UNAPPROVED


def test_unknown_status_fails_loudly() -> None:
    with pytest.raises(SnapshotError, match="approval_status"):
        build_letters([rec(approval_status="Pending")])


def test_read_archive_checks_record_count(tmp_path: Path) -> None:
    path = tmp_path / "a.zip"
    path.write_bytes(make_zip(RECORDS, total=999))
    with pytest.raises(SnapshotError, match="999"):
        read_archive(path)


def test_read_archive_rejects_multiple_members(tmp_path: Path) -> None:
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("a.json", "{}")
        zf.writestr("b.json", "{}")
    with pytest.raises(SnapshotError, match="expected 1 JSON member"):
        read_archive(path)


def test_resolve_partition_rejects_multiple_partitions() -> None:
    index = json.loads(index_json())
    parts = index["results"]["transparency"]["crl"]["partitions"]
    parts.append(parts[0])
    with pytest.raises(SnapshotError, match="expected 1 CRL partition"):
        resolve_partition(index)


def test_ingest_snapshot_end_to_end_and_idempotent(tmp_path: Path) -> None:
    calls: list[str] = []
    web = fake_web({DOWNLOAD_INDEX_URL: index_json(), ZIP_URL: make_zip(RECORDS)}, calls)
    raw, manifests = tmp_path / "raw", tmp_path / "manifests"

    meta = ingest_snapshot(raw, manifests, opener=web)
    assert meta.export_date == date(2026, 10, 5)
    assert (meta.record_count, meta.included_count) == (9, 6)

    manifest_path, meta_path = manifest_paths(manifests, meta.export_date)
    rows = [json.loads(line) for line in manifest_path.read_text().splitlines()]
    assert len(rows) == 9
    assert all("text" not in row for row in rows)  # letter text never goes in git
    raw_rows = (raw / "openfda-crl" / "2026-10-05" / "letters.jsonl").read_text().splitlines()
    assert all(json.loads(line)["text"] is not None for line in raw_rows)

    before = (manifest_path.read_bytes(), meta_path.read_bytes())
    calls.clear()
    ingest_snapshot(raw, manifests, opener=web)
    assert calls == [DOWNLOAD_INDEX_URL]  # archive reused after hash check
    assert (manifest_path.read_bytes(), meta_path.read_bytes()) == before


def test_republished_export_with_different_bytes_is_refused(tmp_path: Path) -> None:
    calls: list[str] = []
    raw, manifests = tmp_path / "raw", tmp_path / "manifests"
    web = fake_web({DOWNLOAD_INDEX_URL: index_json(), ZIP_URL: make_zip(RECORDS)}, calls)
    ingest_snapshot(raw, manifests, opener=web)
    (raw / "openfda-crl" / "2026-10-05" / ZIP_URL.rsplit("/", 1)[1]).unlink()
    changed = fake_web({DOWNLOAD_INDEX_URL: index_json(), ZIP_URL: make_zip(RECORDS[:3])}, calls)
    with pytest.raises(DownloadError, match="expected"):
        ingest_snapshot(raw, manifests, opener=changed)


def _exclusions(*records: dict[str, Any]) -> list[ExclusionReason | None]:
    return [letter.record.exclusion for letter in build_letters(list(records))]


def test_null_type_quoting_complete_response_after_header_is_excluded() -> None:
    late = "Dear sponsor, we approve.\n" + "x" * 2000 + "\nCOMPLETE RESPONSE"
    assert _exclusions(rec(letter_type=..., text=late)) == [ExclusionReason.NOT_COMPLETE_RESPONSE]


def test_null_type_quoted_complete_response_in_header_is_excluded() -> None:
    text = "Your submission constituted a complete response to our action letter."
    assert _exclusions(rec(letter_type=..., text=text)) == [ExclusionReason.NOT_COMPLETE_RESPONSE]


def test_null_type_application_is_not_approvable_is_included() -> None:
    text = "We have reviewed your submission. The application is not approvable."
    assert _exclusions(rec(letter_type=..., text=text)) == [None]


def test_null_type_standalone_complete_response_line_is_included() -> None:
    assert _exclusions(rec(letter_type=..., text="HHS\n  COMPLETE RESPONSE \nbody")) == [None]


def test_non_pdf_name_with_text_is_classified_normally() -> None:
    assert _exclusions(rec(file_name="Some Letter")) == [None]
    assert _exclusions(rec(file_name="Some Letter", text="")) == [ExclusionReason.PLACEHOLDER]


def test_frozen_manifest_change_is_refused_before_writing(tmp_path: Path) -> None:
    calls: list[str] = []
    raw, manifests = tmp_path / "raw", tmp_path / "manifests"
    web = fake_web({DOWNLOAD_INDEX_URL: index_json(), ZIP_URL: make_zip(RECORDS)}, calls)
    meta = ingest_snapshot(raw, manifests, opener=web)
    manifest_path, meta_path = manifest_paths(manifests, meta.export_date)
    letters_path = raw / "openfda-crl" / "2026-10-05" / "letters.jsonl"
    meta_path.write_text(meta.model_copy(update={"manifest_sha256": "0" * 64}).model_dump_json())
    before = (manifest_path.read_bytes(), letters_path.read_bytes(), meta_path.read_bytes())
    with pytest.raises(SnapshotError, match="Re-freeze"):
        ingest_snapshot(raw, manifests, opener=web)
    assert (manifest_path.read_bytes(), letters_path.read_bytes(), meta_path.read_bytes()) == before


def test_application_suffixes_collapse_to_one_base_and_family() -> None:
    built = build_letters(
        [
            rec(application_number=["BLA 761303/ORIGINAL 1"], letter_date="01/01/2020"),
            rec(
                application_number=["BL 761303/S-05", "BLA 761303"],
                letter_date="02/02/2021",
                text=CRL_TEXT + " two",
            ),
            rec(application_number=["NDA 018680/S-074"], letter_date="03/03/2022", text="x"),
        ]
    )
    by = {b.record.letter_id: b.record for b in built}
    assert set(by) == {"crl-bla761303-20200101", "crl-bla761303-20210202", "crl-nda018680-20220303"}
    first, second = by["crl-bla761303-20200101"], by["crl-bla761303-20210202"]
    assert first.family_id == second.family_id == "fam-bla761303"
    assert second.application_numbers == ["BLA 761303"]
    assert first.application_qualifiers == ["BLA 761303/ORIGINAL 1"]
    assert second.application_qualifiers == ["BLA 761303/S-05"]
    assert by["crl-nda018680-20220303"].application_qualifiers == ["NDA 018680/S-074"]


def test_identical_text_is_marked_duplicate() -> None:
    built = build_letters(
        [
            rec(file_name="b.pdf"),
            rec(file_name="a.pdf"),
            rec(file_name="c.pdf", text=CRL_TEXT + " other"),
        ]
    )
    recs = {r.record.source_file_name: r.record for r in built}
    assert recs["a.pdf"].exclusion is None
    assert recs["b.pdf"].exclusion is ExclusionReason.DUPLICATE
    assert recs["b.pdf"].duplicate_of == recs["a.pdf"].letter_id
    assert recs["c.pdf"].exclusion is None
    assert recs["c.pdf"].duplicate_of is None


def test_unparseable_date_fails_loudly_but_missing_is_undated() -> None:
    with pytest.raises(SnapshotError, match=r"bad\.pdf"):
        build_letters([rec(file_name="bad.pdf", letter_date="2019-01-29")])
    assert build_letters([rec(letter_date=...)])[0].record.letter_id.endswith("-undated")


def test_file_stem_fallback_id_without_application_numbers() -> None:
    built = build_letters([rec(application_number=..., file_name="Some Odd-Name.pdf")])
    assert built[0].record.letter_id == "crl-someoddname-20190129"
    assert built[0].record.family_id == "fam-crl-someoddname-20190129"


def test_load_letters_round_trip_and_tamper_detection(tmp_path: Path) -> None:
    calls: list[str] = []
    raw, manifests = tmp_path / "raw", tmp_path / "manifests"
    web = fake_web({DOWNLOAD_INDEX_URL: index_json(), ZIP_URL: make_zip(RECORDS)}, calls)
    ingest_snapshot(raw, manifests, opener=web)
    snap = raw / "openfda-crl" / "2026-10-05"
    loaded = load_letters(snap)
    assert [x.record for x in loaded] == [x.record for x in build_letters(RECORDS)]
    assert any(x.text.startswith("DEPARTMENT") for x in loaded)
    path = snap / "letters.jsonl"
    path.write_text(path.read_text().replace("was not adequate", "was adequate", 1))
    with pytest.raises(SnapshotError, match="sha256"):
        load_letters(snap)


def test_blank_application_number_entries_are_dropped() -> None:
    (letter,) = build_letters([rec(application_number=["NDA 123456", "", "  "])])
    assert letter.record.application_numbers == ["NDA 123456"]


def test_qualifier_only_application_number_names_the_file() -> None:
    with pytest.raises(SnapshotError, match=r"base number.*a\.pdf"):
        build_letters([rec(file_name="a.pdf", application_number=["/S-05"])])
