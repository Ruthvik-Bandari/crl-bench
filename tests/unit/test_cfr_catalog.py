from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from crl_bench.catalogs.cfr import build_cfr_catalog
from crl_bench.catalogs.citations import cfr_sections_in
from crl_bench.catalogs.ecfr import CFR_PARTS, EcfrClient
from crl_bench.hashing import sha256_text
from crl_bench.ingest.snapshot import SnapshotError
from crl_bench.io import atomic_write_text
from crl_bench.schemas import ExtractedLetter, LetterRecord, SourceArchive
from tests.unit.test_ecfr import VERSIONS, Fake, version

EXPORT = "2026-10-05"


def write_letters(tmp_path: Path, letters: list[tuple[str, date | None, str]]) -> tuple[Path, Path]:
    manifests, interim = tmp_path / "m", tmp_path / "i"
    records, rows = [], []
    for lid, day, text in letters:
        records.append(
            LetterRecord(
                letter_id=lid, source_archive=SourceArchive.APPROVED, source_file_name="x.pdf",
                letter_date=day, letter_type=None, application_numbers=[], application_type=None,
                company_name=None, family_id="fam", text_sha256=None, text_chars=len(text),
            ).model_dump_json()
        )  # fmt: skip
        rows.append(
            ExtractedLetter(
                letter_id=lid, text_source="openfda", text=text, text_sha256=sha256_text(text),
                page_spans=[], redactions=[], fully_redacted_pages=None, extractor_version="t",
            ).model_dump_json()
        )  # fmt: skip
    atomic_write_text(manifests / f"openfda-crl-{EXPORT}.jsonl", "\n".join(records) + "\n")
    atomic_write_text(interim / "letters" / EXPORT / "extracted.jsonl", "\n".join(rows) + "\n")
    return manifests, interim


def quiet(tmp_path: Path, fake: Fake) -> EcfrClient:
    return EcfrClient(tmp_path / "raw", fake, sleep=lambda _: None)


def test_cfr_regex() -> None:
    assert cfr_sections_in("21 CFR 314.110(a), 21 C.F.R. § 601.3 and 21CFR 208.24") == [
        "314.110",
        "601.3",
        "208.24",
    ]


def test_catalog_rows_absent_and_clamped(tmp_path: Path) -> None:
    for part in CFR_PARTS:
        VERSIONS.setdefault(str(part), [version(f"{part}.1", "2016-12-23")])
    VERSIONS["314"].append(version("314.110", "2016-12-23"))
    manifests, interim = write_letters(
        tmp_path,
        [
            ("a", date(2018, 5, 1), "see 21 CFR 314.110 and 21 CFR 314.70 and 21 CFR 820.30"),
            ("b", date(2016, 12, 1), "21 CFR 314.110 and 21 CFR 314.70"),
        ],
    )
    fake = Fake()
    res = build_cfr_catalog(
        tmp_path / "raw", manifests, interim, EXPORT, quiet(tmp_path, fake),
        today=date(2026, 10, 10),
    )  # fmt: skip
    got = {(r.section_id, r.as_of): r for r in res.rows}
    assert len(got) == 4  # 820.30 lies outside the covered parts and gets no row
    ok = got["314.110", date(2018, 5, 1)]
    assert ok.exists is True
    assert ok.heading == "Complete response letter."
    assert ok.xml_sha256 is not None
    assert got["314.70", date(2018, 5, 1)].exists is False  # added 2018-06-01
    assert got["314.70", date(2018, 5, 1)].xml_sha256 is None
    early = got["314.70", date(2016, 12, 1)]
    assert (early.exists, early.clamped) == (None, True)
    assert [(a.letter_id, a.section) for a in res.absent] == [("a", "314.70")]
    assert [(a.letter_id, a.section) for a in res.unknown] == [("b", "314.70")]
    assert res.meta.sections_cited == 3
    assert res.meta.sections_needed == 2
    texts = [u for u, _ in fake.calls if "/full/" in u]
    assert all("section=314.110" in u for u in texts)

    # frozen: a re-run is idempotent, offline for texts, and refuses changed letters
    again = build_cfr_catalog(
        tmp_path / "raw", manifests, interim, EXPORT, quiet(tmp_path, Fake())
    )  # fmt: skip
    assert again.rows == res.rows
    manifests2, interim2 = write_letters(tmp_path, [("a", date(2018, 5, 1), "21 CFR 314.110")])
    with pytest.raises(SnapshotError, match="frozen"):
        build_cfr_catalog(
            tmp_path / "raw", manifests2, interim2, EXPORT, quiet(tmp_path, Fake())
        )  # fmt: skip
