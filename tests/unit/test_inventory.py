from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import pytest

from crl_bench.catalogs.cfr import catalog_paths as cfr_paths
from crl_bench.hashing import sha256_text
from crl_bench.ingest.snapshot import SnapshotError
from crl_bench.io import atomic_write_text
from crl_bench.references import inventory
from crl_bench.references.inventory import (
    build_inventory,
    build_rows,
    inventory_paths,
    render_report,
)
from crl_bench.references.resolve import Catalogs
from crl_bench.schemas import CitationStatus, LetterReference
from tests.unit.test_cfr_catalog import EXPORT, write_letters
from tests.unit.test_references import cat  # noqa: F401  (pytest fixture)

LETTERS: list[tuple[str, date | None, str]] = [
    (
        "crl-a",
        date(2018, 6, 1),
        "See 21 CFR 314.50(d), 21 CFR 314.999, ICH Q3C, ICH Q1A(R2), ICH Q99, "
        "section 505(b)(2) of the FD&C Act and the guidance for industry "
        "“Formal Meetings Between the FDA and Sponsors or Applicants of PDUFA Products.”",
    ),
    (
        "crl-b",
        date(2018, 6, 1),
        "21 CFR 314.50, ICH Q1A(R2), 21 CFR 314.999 and guidance for industry "
        "“Some Entirely Unknown Guidance Title Here.”",
    ),
]


def fake_inputs(manifests: Path) -> None:
    """Minimal metas for the pinned inputs: only their manifest hashes matter to the freeze."""
    for name in (
        f"openfda-crl-{EXPORT}.meta.json",
        "catalog-fda-guidance-2026-10-10.meta.json",
        "catalog-ich-2026-10-10.meta.json",
    ):
        atomic_write_text(manifests / name, json.dumps({"manifest_sha256": sha256_text(name)}))
    atomic_write_text(manifests / f"extraction-{EXPORT}.meta.json", "{}\n")
    manifest, meta = cfr_paths(manifests, EXPORT)
    atomic_write_text(manifest, "")
    atomic_write_text(
        meta,
        json.dumps({"manifest_sha256": sha256_text("cfr"), "versions_sha256": {"314": "0" * 64}}),
    )


class Run:
    catalogs: Catalogs

    def __init__(self, tmp_path: Path) -> None:
        self.manifests, self.interim = write_letters(tmp_path, LETTERS)
        fake_inputs(self.manifests)
        self.catalog_dir = tmp_path / "catalogs"
        self.report = tmp_path / "r.md"

    def __call__(self) -> inventory.InventoryResult:
        return build_inventory(self.catalog_dir, self.manifests, self.interim, self.report, EXPORT)


@pytest.fixture
def run(tmp_path: Path, cat: Catalogs, monkeypatch: pytest.MonkeyPatch) -> Run:  # noqa: F811
    monkeypatch.setattr(inventory, "load_catalogs", lambda m, r: cat)
    made = Run(tmp_path)
    made.catalogs = cat
    return made


def test_rows_sorted_with_letter_id_and_no_match_text(cat: Catalogs, tmp_path: Path) -> None:  # noqa: F811
    manifests, interim = write_letters(tmp_path, LETTERS)
    rows, letters = build_rows(manifests, interim, EXPORT, cat)
    assert letters == 2
    keys = [(r.letter_id, r.ref.span.start) for r in rows]
    assert keys == sorted(keys)
    assert {r.letter_id for r in rows} == {"crl-a", "crl-b"}
    for r in rows:
        assert "match_text" not in json.loads(r.model_dump_json())["ref"]
    by_raw = {(r.letter_id, r.ref.raw): r for r in rows}
    assert by_raw[("crl-a", "21 CFR 314.999")].status is CitationStatus.VERIFIED_INVALID
    assert by_raw[("crl-a", "ICH Q3C")].status is CitationStatus.AMBIGUOUS


def test_report_sections_and_determinism(cat: Catalogs, tmp_path: Path) -> None:  # noqa: F811
    manifests, interim = write_letters(tmp_path, LETTERS)
    rows, letters = build_rows(manifests, interim, EXPORT, cat)
    report = render_report(rows, letters, cat, {"314.50": "Content and format"})
    assert report == render_report(rows, letters, cat, {"314.50": "Content and format"})
    for heading in (
        "## 1. Counts by kind and status",
        "## 2. Top 30 resolved targets per kind",
        "## 3. Unresolved FDA guidance strings (top 40)",
        "## 4. Unresolved reasons per kind",
        "## 5. verified_invalid",
        "## 6. ICH ambiguous codes",
        "## 7. Retrieval corpus seed",
    ):
        assert heading in report
    assert "| crl-a | 21 CFR 314.999 |" in report  # verified_invalid lists letter, raw, reason
    assert "some entirely unknown guidance title here" in report
    assert "Q3C(R8), Q3C(R9)" in report  # ambiguous candidates (unverified R5 is not offered)
    # seed: ICH Q1A(R2) is cited by both letters; the CFR section is always in
    seed = report.split("## 7. Retrieval corpus seed")[1]
    assert "| Q1A(R2) |" in seed
    assert "21 CFR 314.50 | Content and format | 2 |" in seed
    assert not re.search(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", report)  # no timestamps


def cat_versions_sha(run: Run) -> dict[str, str]:
    return dict(run.catalogs.ecfr.versions_sha256)


def test_inventory_freeze_and_rerun_is_byte_identical(run: Run) -> None:
    first = run()
    manifest, meta = inventory_paths(run.manifests, EXPORT)
    before = (manifest.read_bytes(), meta.read_bytes(), run.report.read_bytes())
    again = run()
    assert again.meta == first.meta
    assert (manifest.read_bytes(), meta.read_bytes(), run.report.read_bytes()) == before
    assert first.meta.record_count == len(first.rows) > 0
    assert first.meta.letter_count == 2
    # the pinned eCFR sha comes from the loaded history, not from the cfr meta file
    assert first.meta.ecfr_versions_sha256 == cat_versions_sha(run)
    assert first.meta.ecfr_versions_sha256 != {"314": "0" * 64}  # what the fake meta file says


def test_inventory_refuses_when_an_input_catalog_changes(run: Run) -> None:
    run()
    manifest, meta = inventory_paths(run.manifests, EXPORT)
    before = (manifest.read_bytes(), meta.read_bytes(), run.report.read_bytes())
    atomic_write_text(
        run.manifests / "catalog-ich-2026-10-10.meta.json",
        json.dumps({"manifest_sha256": sha256_text("changed")}),
    )
    with pytest.raises(SnapshotError, match="ich_manifest_sha256"):
        run()
    assert (manifest.read_bytes(), meta.read_bytes(), run.report.read_bytes()) == before


def test_inventory_refuses_when_resolution_changes(
    run: Run,
    cat: Catalogs,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run()
    smaller = Catalogs(cat.guidance[1:], cat.ecfr, cat.ich)
    monkeypatch.setattr(inventory, "load_catalogs", lambda m, r: smaller)
    with pytest.raises(SnapshotError, match="frozen references"):
        run()


def test_letter_reference_serializes_as_resolved_plus_letter_id() -> None:
    fields = set(LetterReference.model_fields)
    assert fields == {"ref", "status", "targets", "reason", "letter_id"}
