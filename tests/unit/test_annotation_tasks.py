"""Task export: predictions only, exact offsets, git-ignored default, split stub (synthetic)."""

import json
from datetime import date
from pathlib import Path

import pytest
from typer.testing import CliRunner

from crl_bench.annotation.tasks import (
    DEFAULT_OUT,
    MODEL_PRESEGMENTER,
    MODEL_SILVER_REFS,
    TaskExportError,
    build_task,
    export_tasks,
    load_canonical,
    load_guidance_titles,
    load_silver_refs,
    silver_text,
)
from crl_bench.cli import app
from crl_bench.hashing import sha256_text
from crl_bench.references.resolve import Catalogs, resolve_text
from crl_bench.schemas import (
    CharSpan,
    ExtractedLetter,
    LetterRecord,
    LetterReference,
    RawReference,
)

runner = CliRunner()
ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = ROOT / "data" / "manifests"
TEXT = (
    "COMPLETE RESPONSE\n\nPRODUCT QUALITY\n\n"
    "1. Your process is not validated per 21 CFR 211.68 and ICH Q1A.\n"
    "2. The carton omits the storage statement.\n"
)


def letter(text: str = TEXT, letter_id: str = "crl-syn-20200101") -> ExtractedLetter:
    return ExtractedLetter(
        letter_id=letter_id,
        text_source="openfda",
        text=text,
        text_sha256=sha256_text(text),
        page_spans=[],
        redactions=[],
        fully_redacted_pages=None,
        extractor_version="t",
    )


def ref(raw: str, kind: str, targets: list[str], status: str = "resolved") -> LetterReference:
    s = TEXT.index(raw)
    return LetterReference(
        ref=RawReference(kind=kind, span=CharSpan(start=s, end=s + len(raw)), raw=raw),  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        targets=targets,
        reason="t",
        letter_id="crl-syn-20200101",
    )


def test_task_data_and_prediction_shape() -> None:
    task = build_task(letter(), [ref("21 CFR 211.68", "cfr", ["21 CFR 211.68"])], {})
    assert task["data"] == {
        "text": TEXT,
        "letter_id": "crl-syn-20200101",
        "text_sha256": sha256_text(TEXT),
        "presegment_mode": "numbered",
        "presegment_version": "presegmenter-v2",
    }
    assert build_task(letter(), [], {}, headings=True)["data"]["presegment_mode"] == (
        "numbered+headings"
    )
    assert "annotations" not in task  # code never writes an annotation
    (pred,) = task["predictions"]
    assert pred["model_version"] == MODEL_SILVER_REFS
    labels = [r for r in pred["result"] if r["type"] == "labels"]
    assert len(labels) == 2
    for r in labels:
        v = r["value"]
        assert v["labels"] == ["DEFICIENCY"]
        assert TEXT[v["start"] : v["end"]] == v["text"]
    (area,) = [r for r in pred["result"] if r["type"] == "textarea"]
    assert area["id"] == labels[0]["id"]  # attached to the region that contains the citation
    assert area["value"]["text"] == ["21 CFR 211.68 | named_in_letter"]


def test_no_silver_refs_means_presegmenter_version_and_unresolved_keep_raw_text() -> None:
    assert build_task(letter(), [], {})["predictions"][0]["model_version"] == MODEL_PRESEGMENTER
    amb = ref("ICH Q1A", "ich", ["Q1A(R1)", "Q1A(R2)"], "ambiguous")
    pred = build_task(letter(), [amb], {})["predictions"][0]
    assert next(r for r in pred["result"] if r["type"] == "textarea")["value"]["text"] == [
        "ICH Q1A | named_in_letter"
    ]
    ich = ref("ICH Q1A", "ich", ["Q1A(R2)"])
    pred = build_task(letter(), [ich], {})["predictions"][0]
    assert next(r for r in pred["result"] if r["type"] == "textarea")["value"]["text"] == [
        "ICH Q1A(R2) | named_in_letter"
    ]


def test_silver_text_statute_and_guidance_canonical_forms() -> None:
    st = ref("21 CFR 211.68", "statute", ["PHS Act 351(a)"])
    assert silver_text(st, {}) == "section 351(a) of the Public Health Service Act"
    st = ref("21 CFR 211.68", "statute", ["FD&C Act 505(b)(2)"])
    assert silver_text(st, {}) == "section 505(b)(2) of the Federal Food, Drug, and Cosmetic Act"
    g = ref("21 CFR 211.68", "fda_guidance", ["g-1"])
    assert silver_text(g, {"g-1": "Exact Catalog Title"}) == "Exact Catalog Title"
    assert silver_text(g, {}) == "21 CFR 211.68"  # no title known: raw text


def test_silver_text_round_trips_through_the_resolver_over_the_full_inventory(
    real_catalogs: Catalogs,
) -> None:
    """For every resolved single-target reference in the committed inventory, the suggestion
    parses back to the same target (so accepting it unedited is a faithful reference)."""
    titles = load_guidance_titles(MANIFESTS)
    dates = {}
    for line in (MANIFESTS / "openfda-crl-2026-10-05.jsonl").read_text("utf-8").splitlines():
        rec = LetterRecord.model_validate_json(line)
        dates[rec.letter_id] = rec.letter_date
    checked = 0
    for lid, rows in load_silver_refs(MANIFESTS, "2026-10-05").items():
        for r in rows:
            if r.status.value != "resolved" or len(r.targets) != 1:
                continue
            res = resolve_text(silver_text(r, titles), dates[lid], real_catalogs)
            assert (res.status.value, res.targets) == ("resolved", r.targets), (lid, r.ref.raw)
            checked += 1
    assert checked > 2000


def test_load_canonical_recomputes_the_sha(tmp_path: Path) -> None:
    man, interim = _repo(tmp_path)
    ok = load_canonical(man, interim, "2026-10-05", {"crl-syn-20200101"})
    assert "crl-syn-20200101" in ok
    path = interim / "letters" / "2026-10-05" / "extracted.jsonl"
    row = json.loads(path.read_text())
    row["text"] = row["text"] + "tampered"  # sha fields now stale
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(TaskExportError, match="hashes to"):
        load_canonical(man, interim, "2026-10-05", {"crl-syn-20200101"})


def test_manifest_hash_of_raw_text_is_not_compared(tmp_path: Path) -> None:
    man, interim = _repo(tmp_path)
    path = man / "openfda-crl-2026-10-05.jsonl"
    rec = json.loads(path.read_text())
    rec["text_sha256"] = sha256_text("raw openFDA text, a different string by design")
    path.write_text(json.dumps(rec) + "\n")
    assert "crl-syn-20200101" in load_canonical(man, interim, "2026-10-05", {"crl-syn-20200101"})


def test_canonical_text_must_match_the_committed_extraction_hash(tmp_path: Path) -> None:
    man, interim = _repo(tmp_path)
    q = man / "extraction-2026-10-05.jsonl"
    row = json.loads(q.read_text())
    row["text_sha256"] = sha256_text("a different canonical text")
    q.write_text(json.dumps(row) + "\n")
    with pytest.raises(TaskExportError, match="committed extraction manifest"):
        load_canonical(man, interim, "2026-10-05", {"crl-syn-20200101"})


def test_no_proposals_gives_no_prediction() -> None:
    assert build_task(letter("Dear Sponsor:\n"), [], {})["predictions"] == []


def _repo(tmp_path: Path) -> tuple[Path, Path]:
    man, interim = tmp_path / "manifests", tmp_path / "interim"
    (interim / "letters" / "2026-10-05").mkdir(parents=True)
    man.mkdir()
    lt = letter()
    (interim / "letters" / "2026-10-05" / "extracted.jsonl").write_text(lt.model_dump_json() + "\n")
    rec = {
        "letter_id": lt.letter_id,
        "source_archive": "approved",
        "source_file_name": "x.pdf",
        "letter_date": date(2020, 1, 1).isoformat(),
        "letter_type": None,
        "application_numbers": ["NDA 1"],
        "application_type": "NDA",
        "company_name": None,
        "family_id": "fam-1",
        "text_sha256": lt.text_sha256,
        "text_chars": len(TEXT),
    }
    (man / "openfda-crl-2026-10-05.jsonl").write_text(json.dumps(rec) + "\n")
    quality = {
        "letter_id": lt.letter_id,
        "text_source": "openfda",
        "text_sha256": lt.text_sha256,
        "chars": len(TEXT),
        "openfda_chars": len(TEXT),
        "pdf_chars": None,
        "redactions": 0,
        "openfda_redactions": 0,
        "ocr_pages": 0,
        "pages": None,
        "fully_redacted_pages": None,
        "usable": True,
    }
    (man / "extraction-2026-10-05.jsonl").write_text(json.dumps(quality) + "\n")
    (man / "references-2026-10-05.jsonl").write_text(
        ref("21 CFR 211.68", "cfr", ["21 CFR 211.68"]).model_dump_json() + "\n"
    )
    for f in MANIFESTS.glob("catalog-fda-guidance-*"):  # titles for the suggestions
        (man / f.name).write_bytes(f.read_bytes())
    return man, interim


def test_export_tasks_writes_json(tmp_path: Path) -> None:
    man, interim = _repo(tmp_path)
    out = tmp_path / "t" / "tasks.json"
    n = export_tasks(
        ["crl-syn-20200101"], out, manifest_dir=man, interim_dir=interim, export="2026-10-05"
    )
    assert n == 1
    assert json.loads(out.read_text())[0]["data"]["letter_id"] == "crl-syn-20200101"
    with pytest.raises(TaskExportError, match="no canonical text"):
        export_tasks(["nope"], out, manifest_dir=man, interim_dir=interim, export="2026-10-05")


def test_cli_letters_and_missing_split_manifest(tmp_path: Path) -> None:
    man, interim = _repo(tmp_path)
    out = tmp_path / "o.json"
    args = ["--manifest-dir", str(man), "--interim-dir", str(interim), "--out", str(out)]
    res = runner.invoke(app, ["annotate", "export-tasks", "--letters", "crl-syn-20200101", *args])
    assert res.exit_code == 0
    assert out.is_file()
    res = runner.invoke(app, ["annotate", "export-tasks", "--split", "dev", *args])
    assert res.exit_code == 1
    assert "run `crl-bench gold split` first" in res.output


def test_default_output_is_git_ignored() -> None:
    assert str(DEFAULT_OUT.parent) == "annotation/tasks"
    assert "annotation/tasks/" in (ROOT / ".gitignore").read_text().splitlines()
