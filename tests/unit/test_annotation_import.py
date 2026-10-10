"""Import of Label Studio exports: typed gold, origin computation, and every rejection rule."""

import copy
import json
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import crl_bench.cli as cli
from crl_bench.annotation.importer import (
    AnnotationImportError,
    import_export,
    parse_task,
    reference_origin,
)
from crl_bench.annotation.tasks import CanonicalLetter
from crl_bench.references.resolve import Catalogs
from crl_bench.schemas import (
    CharSpan,
    CitationStatus,
    ExtractedLetter,
    GoldLetter,
    RawReference,
    ResolvedReference,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "labelstudio_export.json"
LID = "crl-synthetic-20200101"
Mutator = Callable[[dict[str, Any]], None]


def export() -> list[dict[str, Any]]:
    return json.loads(FIXTURE.read_text("utf-8"))  # type: ignore[no-any-return]


def canonical(task: dict[str, Any]) -> dict[str, CanonicalLetter]:
    d = task["data"]
    letter = ExtractedLetter(
        letter_id=d["letter_id"],
        text_source="openfda",
        text=d["text"],
        text_sha256=d["text_sha256"],
        page_spans=[],
        redactions=[],
        fully_redacted_pages=None,
        extractor_version="t",
    )
    return {d["letter_id"]: CanonicalLetter(letter, date(2020, 1, 1))}


def resolver(text: str, on: date | None) -> ResolvedReference:
    ref = RawReference(kind="cfr", span=CharSpan(start=0, end=len(text)), raw=text)
    return ResolvedReference(
        ref=ref, status=CitationStatus.RESOLVED, targets=[f"T:{text}"], reason="fake"
    )


def run(task: dict[str, Any]) -> GoldLetter | None:
    return parse_task(task, canonical(export()[0]), "A1", resolver)


def results(task: dict[str, Any]) -> list[dict[str, Any]]:
    return task["annotations"][0]["result"]  # type: ignore[no-any-return]


def item(task: dict[str, Any], rid: str, name: str) -> dict[str, Any]:
    return next(r for r in results(task) if r.get("id") == rid and r.get("from_name") == name)


def test_happy_path_builds_typed_gold() -> None:
    gold = run(export()[0])
    assert gold is not None
    assert (gold.letter_id, gold.annotator, gold.abstain_note) == (LID, "A1", None)
    d1, d2, d3 = gold.deficiencies
    text = export()[0]["data"]["text"]
    assert text[d1.span.start : d1.span.end] == d1.quote
    assert d1.quote.startswith("1. Your")
    assert d1.primary_category.value == "product_quality"
    assert d1.secondary_category is not None
    assert d1.secondary_category.value == "labeling"
    assert [text[r.span.start : r.span.end] == r.quote for r in d1.fda_requests] == [True, True]
    assert d1.note == "E4: spans a page break."
    assert d2.unreadable
    assert d2.secondary_category is None
    assert not d1.unreadable
    assert d3.references == []
    assert d3.fda_requests == []
    assert [r.origin for r in d1.references] == [
        "prediction_accepted",
        "prediction_edited",
        "annotator_added",
    ]
    assert [r.source for r in d1.references] == [
        "named_in_letter",
        "annotator_chosen",
        "annotator_chosen",
    ]
    assert d1.references[0].status is CitationStatus.RESOLVED
    assert d1.references[0].targets == ["T:21 CFR 211.68"]


def test_annotator_identity_is_reduced_to_alias() -> None:
    gold = run(export()[0])
    assert gold is not None
    dumped = gold.model_dump_json()
    assert "annotator@example.org" not in dumped
    assert "Ann" not in dumped.replace("Annotator", "")
    assert json.loads(dumped)["annotator"] == "A1"


def test_abstain_note_and_empty_letter() -> None:
    t = export()[0]
    t["annotations"][0]["result"] = [
        {
            "id": "abs",
            "from_name": "ABSTAIN",
            "to_name": "text",
            "type": "textarea",
            "value": {"text": ["ABSTAIN: not a\ncomplete response letter."]},
        }
    ]
    gold = run(t)
    assert gold is not None
    assert gold.deficiencies == []
    assert gold.abstain_note == "ABSTAIN: not a complete response letter."


def test_unannotated_and_cancelled_tasks_are_skipped() -> None:
    t = export()[0]
    t["annotations"] = []
    assert run(t) is None
    t = export()[0]
    t["annotations"][0]["was_cancelled"] = True
    gold, skipped = import_export([t], canonical(t), "A2", resolver)
    assert gold == []
    assert skipped == 1


def test_origin_without_parent_prediction_uses_all_predictions() -> None:
    t = export()[0]
    del t["annotations"][0]["parent_prediction"]
    gold = run(t)
    assert gold is not None
    assert gold.deficiencies[0].references[0].origin == "prediction_accepted"


def test_no_matching_prediction_means_annotator_added() -> None:
    t = export()[0]
    t["predictions"] = []
    gold = run(t)
    assert gold is not None
    assert {r.origin for r in gold.deficiencies[0].references} == {"annotator_added"}


@pytest.mark.parametrize(
    ("text", "predicted", "origin"),
    [
        ("21 CFR 211.68", ["21 CFR 211.68"], "prediction_accepted"),
        ("21 CFR  211.68", ["21 CFR 211.68"], "prediction_edited"),  # whitespace
        ("ICH Q1A(R2)", ["ICH Q1A (R2)"], "prediction_edited"),  # minor edit
        ("21 CFR 211.68.", ["21 CFR 211.68"], "prediction_edited"),
        ("ICH Q1A(R2)", ["21 CFR 211.68"], "annotator_added"),
        ("anything", [], "annotator_added"),
    ],
)
def test_reference_origin(text: str, predicted: list[str], origin: str) -> None:
    assert reference_origin(text, predicted) == origin


def drop(rid: str, name: str) -> Mutator:
    def go(t: dict[str, Any]) -> None:
        results(t)[:] = [
            r for r in results(t) if not (r.get("id") == rid and r.get("from_name") == name)
        ]

    return go


def set_val(rid: str, name: str, key: str, value: Any) -> Mutator:
    def go(t: dict[str, Any]) -> None:
        item(t, rid, name)["value"][key] = value

    return go


def sha(t: dict[str, Any]) -> None:
    t["data"]["text_sha256"] = "0" * 64


def many_refs(t: dict[str, Any]) -> None:
    lines = [f"21 CFR 211.{i} | annotator_chosen" for i in range(4)]
    item(t, "a1", "references")["value"]["text"] = lines


def move_request(t: dict[str, Any]) -> None:  # q1 is linked to a1; link it to a3 instead
    for r in results(t):
        if r.get("type") == "relation" and r["from_id"] == "q1":
            r["to_id"] = "a3"


def start_on_furniture(t: dict[str, Any]) -> None:
    text = t["data"]["text"]
    s = text.index("Reference ID")
    value = item(t, "a1", "label")["value"]
    value.update(start=s, text=text[s : value["end"]])


def end_on_furniture(t: dict[str, Any]) -> None:
    text = t["data"]["text"]
    e = text.index("Page 2") + len("Page 2")
    value = item(t, "a1", "label")["value"]
    value.update(end=e, text=text[value["start"] : e])


def reverse_relation(t: dict[str, Any]) -> None:
    for r in results(t):
        if r.get("type") == "relation" and r["from_id"] == "q1":
            r["from_id"], r["to_id"] = "a1", "q1"


def overlap(t: dict[str, Any]) -> None:
    text = t["data"]["text"]
    value = item(t, "a2", "label")["value"]
    s = item(t, "a1", "label")["value"]["end"] - 10
    value.update(start=s, text=text[s : value["end"]])
    for r in results(t):
        if r.get("id") == "a2" and "start" in r.get("value", {}):
            r["value"].update(start=s, text=text[s : r["value"]["end"]])


def bad_ref_line(t: dict[str, Any]) -> None:
    item(t, "a1", "references")["value"]["text"] = ["21 CFR 211.68"]


def two_primaries(t: dict[str, Any]) -> None:
    item(t, "a1", "primary_category")["value"]["choices"] = ["labeling", "other"]


CASES: list[tuple[str, Mutator, str]] = [
    ("sha mismatch", sha, "text integrity"),
    ("quote mismatch", set_val("a1", "label", "text", "wrong quote"), "exact span"),
    ("offset out of range", set_val("a3", "label", "end", 10**6), "exact span"),
    ("more than 3 references", many_refs, "references: 0 to 3 entries"),
    (
        "secondary == primary",
        set_val("a1", "secondary_category", "choices", ["product_quality"]),
        "secondary_category differs from primary",
    ),
    ("missing primary", drop("a1", "primary_category"), "primary_category is required"),
    ("two primaries", two_primaries, "primary_category is single-choice"),
    ("request outside its deficiency", move_request, "FDA_REQUEST inside its DEFICIENCY"),
    ("unlinked request", lambda t: results(t).__delitem__(slice(7, 9)), "linked to its DEFICIENCY"),
    ("reversed relation", reverse_relation, "relation FDA_REQUEST -> DEFICIENCY"),
    ("starts on furniture", start_on_furniture, "no page headers or footers"),
    ("ends on furniture", end_on_furniture, "no page headers or footers"),
    ("reference without source", bad_ref_line, "references: text plus source"),
    ("overlapping deficiencies", overlap, "one item, one deficiency"),
]


@pytest.mark.parametrize(("name", "mutate", "rule"), CASES, ids=[c[0] for c in CASES])
def test_codebook_violations_are_rejected_loudly(name: str, mutate: Mutator, rule: str) -> None:
    t = copy.deepcopy(export()[0])
    mutate(t)
    with pytest.raises(AnnotationImportError) as exc:
        run(t)
    msg = str(exc.value)
    assert LID in msg
    assert rule in msg
    assert "codebook rule" in msg
    if name not in ("sha mismatch", "unlinked request", "reversed relation"):
        assert "region " in msg
    if name in ("missing primary", "secondary == primary", "more than 3 references"):
        assert "DEFICIENCY a1" in msg


def test_unlinked_case_deleted_the_relations() -> None:
    # guard for the slice used above: items 7 and 8 are the two relations
    t = export()[0]
    assert [results(t)[i]["type"] for i in (7, 8)] == ["relation", "relation"]


def test_cli_import_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, real_catalogs: Catalogs
) -> None:
    t = export()[0]
    lt = canonical(t)[LID].letter
    man, interim = tmp_path / "m", tmp_path / "i"
    (interim / "letters" / "2026-10-05").mkdir(parents=True)
    man.mkdir()
    (interim / "letters" / "2026-10-05" / "extracted.jsonl").write_text(lt.model_dump_json() + "\n")
    (man / "openfda-crl-2026-10-05.jsonl").write_text(
        json.dumps(
            {
                "letter_id": LID,
                "source_archive": "approved",
                "source_file_name": "x.pdf",
                "letter_date": "2020-01-01",
                "letter_type": None,
                "application_numbers": ["NDA 1"],
                "application_type": "NDA",
                "company_name": None,
                "family_id": "fam-1",
                "text_sha256": lt.text_sha256,
                "text_chars": len(lt.text),
            }
        )
        + "\n"
    )
    monkeypatch.setattr(cli, "load_catalogs", lambda *_a, **_k: real_catalogs)
    src = tmp_path / "ls.json"
    src.write_text(json.dumps([t]))
    out = tmp_path / "gold" / "A1.jsonl"
    args = ["--manifest-dir", str(man), "--interim-dir", str(interim), "--out", str(out)]
    res = CliRunner().invoke(
        cli.app, ["annotate", "import", str(src), "--annotator-alias", "A1", *args]
    )
    assert res.exit_code == 0, res.output
    gold = GoldLetter.model_validate_json(out.read_text().splitlines()[0])
    ref = gold.deficiencies[0].references[0]
    assert (ref.text, ref.status, ref.targets) == (
        "21 CFR 211.68",
        CitationStatus.RESOLVED,
        ["21 CFR 211.68"],
    )
    assert "annotator@example.org" not in out.read_text()
    bad = CliRunner().invoke(
        cli.app, ["annotate", "import", str(src), "--annotator-alias", "B7", *args]
    )
    assert bad.exit_code == 1
    t["data"]["text_sha256"] = "0" * 64
    src.write_text(json.dumps([t]))
    res = CliRunner().invoke(
        cli.app, ["annotate", "import", str(src), "--annotator-alias", "A1", *args]
    )
    assert res.exit_code == 1
    assert "text integrity" in res.output
