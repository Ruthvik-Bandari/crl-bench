from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

from crl_bench import cli
from crl_bench.catalogs.fda_guidance import (
    CATALOG_URL,
    catalog_paths,
    ingest_fda_guidance,
    load_guidance_records,
    parse_catalog,
)
from crl_bench.hashing import sha256_bytes
from crl_bench.ingest.download import DownloadError
from crl_bench.ingest.snapshot import SnapshotError
from tests.unit.test_download import opener_for

SLUG = "/regulatory-information/search-fda-guidance-documents/"


def row(slug: str | None = "alpha", **over: str) -> dict[str, str]:
    base = {
        "title": f'<a href="{SLUG}{slug}">Alpha Guidance</a>' if slug else "No link here",
        "field_associated_media_2": (
            '<a href="/media/120958/download">PDF (137.72 KB)'
            '<span class="sr-only">PDF of Alpha</span></a>'
        ),
        "field_issue_datetime": "07/01/2001",
        "field_issuing_office_taxonomy": "Office of Nutrition",
        "field_health_topics": "",
        "term_node_tid": "x",
        "field_topics": "",
        "topics-product": "x",
        "field_final_guidance_1": "Final",
        "open-comment": "  No ",
        "field_comment_close_date": "",
        "field_docket_number": (
            '<a href="https://www.regulations.gov/docket/FDA-2020-D-1954">FDA-2020-D-1954</a>'
        ),
        "field_communication_type": "Guidance",
        "field_center": "Human Foods Program",
        "field_regulated_product_field": "Food &amp; Beverages",
        "changed": '<time datetime="2024-10-01T07:00:53-04:00">2024-10-01 07:00</time>\n',
    }
    base.update(over)
    return base


def body(rows: list[dict[str, str]]) -> bytes:
    return json.dumps(rows).encode()


def test_parse_fields() -> None:
    records, without = parse_catalog(body([row()]))
    assert without == 0
    [r] = records
    assert r.guidance_id == "alpha"
    assert r.title == "Alpha Guidance"
    assert r.status == "final"
    assert r.issue_date == date(2001, 7, 1)
    assert r.docket == "FDA-2020-D-1954"
    assert r.center == ["Human Foods Program"]
    assert r.office == ["Office of Nutrition"]
    assert r.communication_type == "Guidance"
    assert r.page_url == f"https://www.fda.gov{SLUG}alpha"
    assert r.pdf_url == "https://www.fda.gov/media/120958/download"


def test_title_entities_unescaped_and_whitespace_collapsed() -> None:
    title = f'<a href="{SLUG}q">FDA&#039;s  Rule\n for &quot;Pets&quot; &amp; Co</a>'
    [r], _ = parse_catalog(body([row("q", title=title)]))
    assert r.title == 'FDA\'s Rule for "Pets" & Co'


def test_empty_optional_fields_become_none() -> None:
    [r], _ = parse_catalog(
        body(
            [
                row(
                    field_issue_datetime="",
                    field_associated_media_2="",
                    field_docket_number="",
                    field_center="",
                    field_issuing_office_taxonomy="",
                    field_communication_type="",
                )
            ]
        )
    )
    assert (r.issue_date, r.pdf_url, r.docket, r.communication_type) == (None,) * 4
    assert (r.center, r.office) == ([], [])


def test_draft_status_case_insensitive() -> None:
    [r], _ = parse_catalog(body([row(field_final_guidance_1="Draft")]))
    assert r.status == "draft"


def test_unknown_status_names_the_record() -> None:
    with pytest.raises(SnapshotError, match=r"Alpha Guidance.*Withdrawn"):
        parse_catalog(body([row(field_final_guidance_1="Withdrawn")]))


def test_bad_date_and_bad_media_link_raise() -> None:
    with pytest.raises(SnapshotError, match="bad issue date"):
        parse_catalog(body([row(field_issue_datetime="2001-07-01")]))
    with pytest.raises(SnapshotError, match="unexpected media link"):
        parse_catalog(body([row(field_associated_media_2='<a href="http://x.com/a.pdf">PDF</a>')]))


def test_records_without_link_are_counted_not_listed() -> None:
    records, without = parse_catalog(body([row("a"), row(None), row("b", title="")]))
    assert [r.guidance_id for r in records] == ["a"]
    assert without == 2


def test_duplicate_slug_raises() -> None:
    with pytest.raises(SnapshotError, match="duplicate guidance slug 'alpha'"):
        parse_catalog(body([row("alpha"), row("alpha")]))


@pytest.mark.parametrize("data", [b"not json", b'{"a": 1}', b"[1]"])
def test_malformed_catalog_raises(data: bytes) -> None:
    with pytest.raises(SnapshotError):
        parse_catalog(data)


def test_records_sorted_by_id() -> None:
    records, _ = parse_catalog(body([row("b"), row("a")]))
    assert [r.guidance_id for r in records] == ["a", "b"]


ROWS = [
    row("b", field_final_guidance_1="Draft", field_issue_datetime=""),
    row("a", field_associated_media_2=""),
    row(None),
]


def test_ingest_freezes_and_reuses(tmp_path: Path) -> None:
    raw, man = tmp_path / "raw", tmp_path / "man"
    calls: list[str] = []
    first = ingest_fda_guidance(
        raw, man, today=date(2026, 10, 10), opener=opener_for(body(ROWS), calls)
    )
    manifest, meta_path = catalog_paths(man, date(2026, 10, 10))
    assert manifest.name == "catalog-fda-guidance-2026-10-10.jsonl"
    assert calls == [CATALOG_URL]
    m = first.meta
    assert (m.record_count, m.final_count, m.draft_count) == (2, 1, 1)
    assert (m.records_without_link, m.with_pdf_count, m.without_issue_date_count) == (1, 1, 1)
    assert m.source_sha256 == sha256_bytes(body(ROWS))
    assert load_guidance_records(man) == first.records

    before = (manifest.read_bytes(), meta_path.read_bytes())
    # A later run on another day reuses the frozen date and the frozen raw file.
    calls.clear()
    again = ingest_fda_guidance(
        raw, man, today=date(2030, 1, 1), opener=opener_for(body(ROWS), calls)
    )
    assert calls == []
    assert again.meta.fetch_date == date(2026, 10, 10)
    assert (manifest.read_bytes(), meta_path.read_bytes()) == before
    assert sorted(p.name for p in man.iterdir()) == [manifest.name, meta_path.name]


def test_ingest_refuses_changed_source_before_writing(tmp_path: Path) -> None:
    raw, man = tmp_path / "raw", tmp_path / "man"
    ingest_fda_guidance(raw, man, today=date(2026, 10, 10), opener=opener_for(body(ROWS)))
    manifest, meta_path = catalog_paths(man, date(2026, 10, 10))
    before = (manifest.read_bytes(), meta_path.read_bytes())
    next(raw.rglob("*.json")).unlink()  # raw is git-ignored, so a fresh clone lacks it
    with pytest.raises(DownloadError, match="sha256"):
        ingest_fda_guidance(raw, man, opener=opener_for(body([row("zzz")])))
    assert (manifest.read_bytes(), meta_path.read_bytes()) == before


def test_ingest_first_freeze_defaults_to_utc_today(tmp_path: Path) -> None:
    result = ingest_fda_guidance(tmp_path / "r", tmp_path / "m", opener=opener_for(body(ROWS)))
    assert result.meta.fetch_date == datetime.now(UTC).date()


def test_load_without_snapshot_raises(tmp_path: Path) -> None:
    with pytest.raises(SnapshotError, match="not found"):
        load_guidance_records(tmp_path)


def test_cli_prints_counts_including_records_without_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = ingest_fda_guidance(
        tmp_path / "r", tmp_path / "m", today=date(2026, 10, 10), opener=opener_for(body(ROWS))
    )
    monkeypatch.setattr(cli, "ingest_fda_guidance", lambda raw, man: result)
    out = CliRunner().invoke(cli.app, ["catalog", "fda-guidance"])
    assert out.exit_code == 0, out.output
    assert "2 records (1 final, 1 draft)" in out.stdout
    assert "1 with a PDF" in out.stdout
    assert "1 without an issue date" in out.stdout
    assert "1 records without a title link" in out.stdout


def test_block_tags_separate_office_and_center_parts() -> None:
    [r], _ = parse_catalog(
        body(
            [
                row(
                    field_issuing_office_taxonomy="a<br><br>b",
                    field_center=" Center for Veterinary Medicine<br> <br>Human Foods Program<br>",
                    title=f'<a href="{SLUG}x">x<br>y</a>',
                    field_communication_type="p<p>q",
                )
            ]
        )
    )
    assert r.office == ["a", "b"]
    assert r.center == ["Center for Veterinary Medicine", "Human Foods Program"]
    assert r.title == "x y"
    assert r.communication_type == "p q"


@pytest.mark.parametrize(
    ("snippet", "expected"),
    [
        ("None found", None),
        ("none FOUND", None),
        ("<a href='x'>FDA-2020-D-0001.</a>", "FDA-2020-D-0001"),
        ("FDA-2020-D-0001 and FDA-2020-D-0002", "FDA-2020-D-0001 and FDA-2020-D-0002"),
        (".", None),
    ],
)
def test_docket_normalisation(snippet: str, expected: str | None) -> None:
    [r], _ = parse_catalog(body([row(field_docket_number=snippet)]))
    assert r.docket == expected


def test_load_rejects_tampered_manifest_and_row_count(tmp_path: Path) -> None:
    man = tmp_path / "man"
    ingest_fda_guidance(
        tmp_path / "r", man, today=date(2026, 10, 10), opener=opener_for(body(ROWS))
    )
    manifest, meta_path = catalog_paths(man, date(2026, 10, 10))
    good = manifest.read_text("utf-8")
    manifest.write_text(good.replace("Alpha", "Beta"), "utf-8")
    with pytest.raises(SnapshotError, match="sha256"):
        load_guidance_records(man)
    manifest.write_text(good, "utf-8")
    meta = json.loads(meta_path.read_text("utf-8"))
    meta["record_count"] = 5
    meta_path.write_text(json.dumps(meta), "utf-8")
    with pytest.raises(SnapshotError, match="rows"):
        load_guidance_records(man)
