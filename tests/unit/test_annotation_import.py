"""Import of Label Studio exports: typed gold, origin computation, and every rejection rule.

The base export is a REAL Label Studio 1.23 export (tests/fixtures/labelstudio/real_export.json,
made over the REST API from two synthetic letters; see tests/fixtures/labelstudio/README.md).
"""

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
    _Pred,
    assign_origins,
    import_export,
    parse_task,
)
from crl_bench.annotation.tasks import CanonicalLetter, load_guidance_titles
from crl_bench.hashing import sha256_text
from crl_bench.references.resolve import Catalogs, resolve_text
from crl_bench.schemas import (
    CitationStatus,
    ExtractedLetter,
    GoldLetter,
    LetterReference,
    ResolvedReference,
)

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "labelstudio"
MANIFESTS = Path(__file__).resolve().parents[2] / "data" / "manifests"
A = "crl-synthetic-a-20200304"
B = "crl-synthetic-b-20200304"
Mutator = Callable[[dict[str, Any]], None]


def export() -> list[dict[str, Any]]:
    return json.loads((FIX / "real_export.json").read_text("utf-8"))  # type: ignore[no-any-return]


def task_a() -> dict[str, Any]:
    return next(t for t in export() if t["data"]["letter_id"] == A)


def fixture_letters() -> dict[str, Any]:
    return json.loads((FIX / "synthetic_letters.json").read_text("utf-8"))  # type: ignore[no-any-return]


def canonical() -> dict[str, CanonicalLetter]:
    fx = fixture_letters()
    on = date.fromisoformat(fx["letter_date"])
    out = {}
    for row in fx["letters"]:
        assert sha256_text(row["text"]) == row["text_sha256"]
        letter = ExtractedLetter(
            letter_id=row["letter_id"],
            text_source="openfda",
            text=row["text"],
            text_sha256=row["text_sha256"],
            page_spans=[],
            redactions=[],
            fully_redacted_pages=None,
            extractor_version="synthetic",
        )
        out[row["letter_id"]] = CanonicalLetter(letter, on)
    return out


def silver() -> dict[str, list[LetterReference]]:
    out: dict[str, list[LetterReference]] = {}
    for r in fixture_letters()["silver_refs"]:
        row = LetterReference.model_validate(r)
        out.setdefault(row.letter_id, []).append(row)
    return out


def fake_resolver(text: str, on: date | None) -> ResolvedReference:
    from crl_bench.schemas import CharSpan, RawReference

    ref = RawReference(kind="cfr", span=CharSpan(start=0, end=len(text)), raw=text)
    return ResolvedReference(
        ref=ref, status=CitationStatus.RESOLVED, targets=[f"T:{text}"], reason="fake"
    )


@pytest.fixture
def run(real_catalogs: Catalogs) -> Callable[[dict[str, Any]], GoldLetter | None]:
    titles = load_guidance_titles(MANIFESTS)

    def go(task: dict[str, Any]) -> GoldLetter | None:
        return parse_task(
            task,
            canonical(),
            "A1",
            lambda t, on: resolve_text(t, on, real_catalogs),
            silver(),
            titles,
        )

    return go


Run = Callable[[dict[str, Any]], GoldLetter | None]


def results(task: dict[str, Any]) -> list[dict[str, Any]]:
    return task["annotations"][0]["result"]  # type: ignore[no-any-return]


def item(task: dict[str, Any], rid: str, name: str) -> dict[str, Any]:
    return next(r for r in results(task) if r.get("id") == rid and r.get("from_name") == name)


def test_real_export_imports_to_typed_gold(run: Run) -> None:
    gold = run(task_a())
    assert gold is not None
    assert (gold.letter_id, gold.annotator, gold.abstain_note) == (A, "A1", None)
    d1, d2, d3 = gold.deficiencies
    text = canonical()[A].letter.text
    assert text[d1.span.start : d1.span.end] == d1.quote
    assert d1.quote.startswith("1. The stability")
    assert d1.primary_category.value == "product_quality"
    assert d1.secondary_category is not None
    assert d1.secondary_category.value == "labeling"
    assert [text[r.span.start : r.span.end] == r.quote for r in d1.fda_requests] == [True, True]
    assert d1.note.startswith("E4")
    assert d2.unreadable
    assert d2.secondary_category is None
    assert not d1.unreadable
    assert d3.references == []
    assert d3.fda_requests == []
    assert [r.origin for r in d1.references] == ["prediction_accepted", "annotator_added"]
    assert [r.source for r in d1.references] == ["named_in_letter", "annotator_chosen"]
    assert d1.references[0].status is CitationStatus.RESOLVED
    assert d1.references[0].targets == ["21 CFR 211.166"]
    assert d1.references[1].targets == ["21 CFR 211.68"]
    assert d1.rejected_predictions == ["ICH Q1A(R2)"]


def test_abstain_task_from_the_real_export(run: Run) -> None:
    task = next(t for t in export() if t["data"]["letter_id"] == B)
    gold = run(task)
    assert gold is not None
    assert gold.deficiencies == []
    assert gold.abstain_note == "ABSTAIN: not a complete response letter."


def test_annotator_identity_is_reduced_to_alias(run: Run) -> None:
    gold = run(task_a())
    assert gold is not None
    dumped = gold.model_dump_json()
    assert json.loads(dumped)["annotator"] == "A1"
    raw = (FIX / "real_export.json").read_text()
    assert "@" not in raw
    assert "completed_by" not in raw


def test_unannotated_and_cancelled_tasks_are_skipped() -> None:
    t = task_a()
    t["annotations"] = []
    gold, skipped = import_export([t], canonical(), "A2", fake_resolver, silver(), {})
    assert gold == []
    assert skipped == 1
    t = task_a()
    t["annotations"][0]["was_cancelled"] = True
    assert import_export([t], canonical(), "A2", fake_resolver, silver(), {})[1] == 1


def test_origin_uses_rebuilt_baseline_not_the_exports_predictions(run: Run) -> None:
    t = task_a()
    t["annotations"][0]["prediction"]["result"] = []  # a doctored export cannot change origins
    gold = run(t)
    assert gold is not None
    assert gold.deficiencies[0].references[0].origin == "prediction_accepted"


def test_no_predictions_shown_means_annotator_added(run: Run) -> None:
    t = task_a()
    t["predictions"] = []
    del t["annotations"][0]["parent_prediction"]
    gold = run(t)
    assert gold is not None
    assert {r.origin for r in gold.deficiencies[0].references} == {"annotator_added"}
    assert gold.deficiencies[0].rejected_predictions == []


@pytest.mark.parametrize("missing", ["presegment_mode", "presegment_version"])
def test_missing_presegment_fields_fail_loudly(run: Run, missing: str) -> None:
    t = task_a()
    del t["data"][missing]
    with pytest.raises(AnnotationImportError, match="presegment_mode/presegment_version"):
        run(t)


def test_baseline_is_rebuilt_with_the_exported_mode_and_version(run: Run) -> None:
    t = task_a()
    t["data"]["presegment_version"] = "presegmenter-v0"
    with pytest.raises(AnnotationImportError, match="pre-segmenter presegmenter-v0"):
        run(t)
    t["data"]["presegment_version"] = "presegmenter-v2"
    # Mode is honored: with headings the rebuild also holds the unnumbered sections.
    from crl_bench.annotation.tasks import build_prediction

    text = canonical()[A].letter.text
    plain = build_prediction(text, silver()[A], {}, headings=False)
    heads = build_prediction(text, silver()[A], {}, headings=True)
    assert plain is not None
    assert heads is not None
    t["data"]["presegment_mode"] = "numbered+headings"
    assert run(t) is not None
    t["data"]["presegment_mode"] = "bogus"
    with pytest.raises(AnnotationImportError, match="presegment_mode"):
        run(t)


HEADED = (
    "Dear Sponsor:\n\nPRODUCT QUALITY\n\n"
    "1. Your stability data do not support the shelf life, as required by 21 CFR 211.166.\n\n"
    "NONCLINICAL\n\n"
    "The nonclinical package has no impurity study, so a qualification under 21 CFR 314.50 is "
    "needed.\n\nSincerely,\n"
)


def headed_task(mode: str) -> tuple[dict[str, Any], dict[str, CanonicalLetter], dict[str, Any]]:
    """A task over HEADED where the annotator's one deficiency is the unnumbered NONCLINICAL
    section, carrying the reference the pre-segmenter's heading mode proposes for it."""
    from crl_bench.schemas import CharSpan, RawReference

    lid = "crl-synthetic-headed-20200304"
    letter = ExtractedLetter(
        letter_id=lid,
        text_source="openfda",
        text=HEADED,
        text_sha256=sha256_text(HEADED),
        page_spans=[],
        redactions=[],
        fully_redacted_pages=None,
        extractor_version="synthetic",
    )
    a = HEADED.index("21 CFR 211.166")
    b = HEADED.index("21 CFR 314.50")
    refs = {
        lid: [
            LetterReference(
                ref=RawReference(
                    kind="cfr", span=CharSpan(start=x, end=x + 14), raw=HEADED[x : x + 14]
                ),
                status=CitationStatus.RESOLVED,
                targets=[HEADED[x : x + 14]],
                reason="synthetic",
                letter_id=lid,
            )
            for x in (a, b)
        ]
    }
    start = HEADED.index("The nonclinical")
    end = HEADED.index("is needed.") + len("is needed.")
    value = {"start": start, "end": end, "text": HEADED[start:end]}
    t = task_a()
    t["data"].update(
        {
            "letter_id": lid,
            "text": HEADED,
            "text_sha256": letter.text_sha256,
            "presegment_mode": mode,
        }
    )
    t["predictions"] = [1]
    t["annotations"][0]["result"] = [
        {"id": "d", "from_name": "deficiency", "to_name": "text", "type": "labels",
         "value": {**value, "labels": ["DEFICIENCY"]}},
        {"id": "d", "from_name": "primary_category", "to_name": "text", "type": "choices",
         "value": {**value, "choices": ["nonclinical"]}},
        {"id": "d", "from_name": "references", "to_name": "text", "type": "textarea",
         "value": {**value, "text": ["21 CFR 314.50 | named_in_letter"]}},
    ]  # fmt: skip
    return t, {lid: CanonicalLetter(letter, None)}, refs


def test_each_recorded_presegment_mode_yields_its_own_origin_baseline() -> None:
    from crl_bench.annotation.tasks import build_prediction

    t, canon, refs = headed_task("numbered")
    lid = t["data"]["letter_id"]
    plain = build_prediction(HEADED, refs[lid], {}, headings=False)
    heads = build_prediction(HEADED, refs[lid], {}, headings=True)
    assert plain is not None
    assert heads is not None
    kinds = [r["value"]["text"][:12] for r in plain["result"] if r["type"] == "labels"]
    hkinds = [r["value"]["text"][:12] for r in heads["result"] if r["type"] == "labels"]
    assert plain != heads
    assert kinds == ["1. Your stab"]
    assert hkinds == ["1. Your stab", "The nonclini"]  # the headings baseline adds the section

    origins = {}
    for mode in ("numbered", "numbered+headings"):
        task, canon, refs = headed_task(mode)
        gold = parse_task(task, canon, "A1", fake_resolver, refs, {})
        assert gold is not None
        (d,) = gold.deficiencies
        assert d.quote.startswith("The nonclinical")
        origins[mode] = [r.origin for r in d.references]
    assert origins == {
        "numbered": ["annotator_added"],  # no numbered proposal covers the section
        "numbered+headings": ["prediction_accepted"],
    }


def test_predictions_shown_but_not_rebuildable_fails_loudly() -> None:
    t = task_a()
    fx = canonical()
    plain = fx[A].letter.model_copy(update={"text": "Nothing to propose.\n"})
    plain = plain.model_copy(update={"text_sha256": sha256_text(plain.text)})
    t["data"]["text_sha256"] = plain.text_sha256
    t["data"]["text"] = plain.text
    t["annotations"][0]["result"] = []
    with pytest.raises(AnnotationImportError, match="origin baseline"):
        parse_task(t, {A: CanonicalLetter(plain, None)}, "A1", fake_resolver, {}, {})


def pred(text: str, status: CitationStatus, *targets: str) -> _Pred:
    return _Pred(text, status, frozenset(targets))


R, AMB, UNR = CitationStatus.RESOLVED, CitationStatus.AMBIGUOUS, CitationStatus.UNRESOLVED


def test_origin_rule_accepted_edited_added_and_rejected() -> None:
    preds = [pred("21 CFR 211.68", R, "21 CFR 211.68"), pred("ICH Q5A", AMB, "Q5A(R1)", "Q5A(R2)")]
    finals = [
        ("21  cfr 211.68", frozenset({"21 CFR 211.68"})),  # whitespace and case only
        ("ICH Q5A(R2)", frozenset({"Q5A(R2)"})),  # narrowed an ambiguous prediction
        ("21 CFR 314.50", frozenset({"21 CFR 314.50"})),
    ]
    origins, rejected = assign_origins(finals, preds)
    assert origins == ["prediction_accepted", "prediction_edited", "annotator_added"]
    assert rejected == []


def test_origin_same_target_set_and_unresolved_similarity() -> None:
    p = [pred("21 CFR 211.68(a)", R, "21 CFR 211.68")]
    assert assign_origins([("21 CFR 211.68", frozenset({"21 CFR 211.68"}))], p)[0] == [
        "prediction_edited"
    ]
    u = [pred("Guidance for Industry Stability Testing", UNR)]
    assert assign_origins([("Guidance for Industry: Stability Testing", frozenset())], u)[0] == [
        "prediction_edited"
    ]
    far = assign_origins([("Something unrelated entirely", frozenset())], u)
    assert far == (["annotator_added"], ["Guidance for Industry Stability Testing"])


def test_each_prediction_matches_at_most_one_final() -> None:
    p = [pred("21 CFR 211.68", R, "21 CFR 211.68")]
    finals = [("21 CFR 211.68", frozenset({"21 CFR 211.68"}))] * 2
    assert assign_origins(finals, p)[0] == ["prediction_accepted", "annotator_added"]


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
    item(t, "dA", "references")["value"]["text"] = [
        f"21 CFR 211.{i} | annotator_chosen" for i in range(4)
    ]


def relink(t: dict[str, Any]) -> None:  # request rA belongs to dA; link it to dC instead
    for r in results(t):
        if r.get("type") == "relation" and r["from_id"] == "rA":
            r["to_id"] = "dC"


def start_on_furniture(t: dict[str, Any]) -> None:
    text = t["data"]["text"]
    s = text.index("Reference ID")
    value = item(t, "dA", "deficiency")["value"]
    value.update(start=s, text=text[s : value["end"]])


def end_on_furniture(t: dict[str, Any]) -> None:
    text = t["data"]["text"]
    e = text.index("Page 2") + len("Page 2")
    value = item(t, "dA", "deficiency")["value"]
    value.update(end=e, text=text[value["start"] : e])


def overlap(t: dict[str, Any]) -> None:
    text = t["data"]["text"]
    s = item(t, "dA", "deficiency")["value"]["end"] - 10
    for r in results(t):
        if r.get("id") == "dB" and "start" in r.get("value", {}):
            r["value"].update(start=s, text=text[s : r["value"]["end"]])


def no_relations(t: dict[str, Any]) -> None:
    results(t)[:] = [r for r in results(t) if r.get("type") != "relation"]


def bad_ref_line(t: dict[str, Any]) -> None:
    item(t, "dA", "references")["value"]["text"] = ["21 CFR 211.68"]


def two_primaries(t: dict[str, Any]) -> None:
    item(t, "dA", "primary_category")["value"]["choices"] = ["labeling", "other"]


def orphan_field(t: dict[str, Any]) -> None:
    item(t, "dA", "note")["id"] = "nope"


def empty_quote(t: dict[str, Any]) -> None:  # what saveTextResult="no" produces
    for r in results(t):
        if r.get("type") == "labels":
            r["value"].pop("text")


def abstain_with_spans(t: dict[str, Any]) -> None:
    results(t).append(
        {
            "id": "abs",
            "from_name": "ABSTAIN",
            "to_name": "text",
            "type": "textarea",
            "value": {"text": ["ABSTAIN: unreadable."]},
        }
    )


CASES: list[tuple[str, Mutator, str]] = [
    ("sha mismatch", sha, "text integrity"),
    ("quote mismatch", set_val("dA", "deficiency", "text", "wrong quote"), "exact span"),
    ("quote missing", empty_quote, "saveTextResult"),
    ("offset out of range", set_val("dC", "deficiency", "end", 10**6), "exact span"),
    ("more than 3 references", many_refs, "references: 0 to 3 entries"),
    (
        "secondary == primary",
        set_val("dA", "secondary_category", "choices", ["product_quality"]),
        "secondary_category differs from primary",
    ),
    ("missing primary", drop("dA", "primary_category"), "primary_category is required"),
    ("two primaries", two_primaries, "primary_category is single-choice"),
    ("request outside its deficiency", relink, "FDA_REQUEST inside its DEFICIENCY"),
    ("unlinked request", no_relations, "linked to its DEFICIENCY"),
    ("starts on furniture", start_on_furniture, "no page headers or footers"),
    ("ends on furniture", end_on_furniture, "no page headers or footers"),
    ("reference without source", bad_ref_line, "references: text plus source"),
    ("overlapping deficiencies", overlap, "one item, one deficiency"),
    ("field for an unknown region", orphan_field, "unknown region id"),
    ("abstain with deficiencies", abstain_with_spans, "abstain note"),
]


@pytest.mark.parametrize(("name", "mutate", "rule"), CASES, ids=[c[0] for c in CASES])
def test_codebook_violations_are_rejected_loudly(
    run: Run, name: str, mutate: Mutator, rule: str
) -> None:
    t = copy.deepcopy(task_a())
    mutate(t)
    with pytest.raises(AnnotationImportError) as exc:
        run(t)
    msg = str(exc.value)
    assert A in msg
    assert rule in msg
    assert "codebook rule" in msg
    if name in ("missing primary", "secondary == primary", "more than 3 references"):
        assert "DEFICIENCY dA" in msg
        assert "region " in msg


def test_abstain_requires_prefix(run: Run) -> None:
    t = next(t for t in export() if t["data"]["letter_id"] == B)
    t["annotations"][0]["result"][:] = [
        {
            "id": "abs",
            "from_name": "ABSTAIN",
            "to_name": "text",
            "type": "textarea",
            "value": {"text": ["not a complete response letter."]},
        }
    ]
    with pytest.raises(AnnotationImportError, match='must start with "ABSTAIN:"'):
        run(t)


def test_abstain_needs_a_reason_sentence(run: Run) -> None:
    t = next(t for t in export() if t["data"]["letter_id"] == B)
    t["annotations"][0]["result"][:] = [
        {
            "id": "abs",
            "from_name": "ABSTAIN",
            "to_name": "text",
            "type": "textarea",
            "value": {"text": ["ABSTAIN:  "]},
        }
    ]
    with pytest.raises(AnnotationImportError, match="needs one sentence"):
        run(t)


def test_relation_in_either_direction_is_accepted(run: Run) -> None:
    t = task_a()
    for r in results(t):
        if r.get("type") == "relation":
            r["from_id"], r["to_id"] = r["to_id"], r["from_id"]
    gold = run(t)
    assert gold is not None
    assert len(gold.deficiencies[0].fda_requests) == 2


def test_request_linked_to_two_deficiencies_is_ambiguous(run: Run) -> None:
    t = task_a()
    results(t).append({"id": "x", "from_id": "rA", "to_id": "dB", "type": "relation"})
    with pytest.raises(AnnotationImportError, match="one ask, one deficiency"):
        run(t)


@pytest.mark.parametrize("bad", [{"not": "a list"}, ["str"], [{"data": 3}], [{"data": {}}]])
def test_malformed_exports_raise_the_typed_error(bad: Any) -> None:
    with pytest.raises(AnnotationImportError):
        import_export(bad, canonical(), "A1", fake_resolver, {}, {})


def test_cli_import_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, real_catalogs: Catalogs
) -> None:
    man, interim = tmp_path / "m", tmp_path / "i"
    (interim / "letters" / "2026-10-05").mkdir(parents=True)
    man.mkdir()
    lines, recs = [], []
    for lid, c in canonical().items():
        lines.append(c.letter.model_dump_json())
        recs.append(
            json.dumps(
                {
                    "letter_id": lid,
                    "source_archive": "approved",
                    "source_file_name": "x.pdf",
                    "letter_date": "2020-03-04",
                    "letter_type": None,
                    "application_numbers": ["NDA 1"],
                    "application_type": "NDA",
                    "company_name": None,
                    "family_id": "fam-1",
                    "text_sha256": c.letter.text_sha256,
                    "text_chars": len(c.letter.text),
                }
            )
        )
    (interim / "letters" / "2026-10-05" / "extracted.jsonl").write_text("\n".join(lines) + "\n")
    (man / "openfda-crl-2026-10-05.jsonl").write_text("\n".join(recs) + "\n")
    quality = [
        json.dumps(
            {
                "letter_id": lid,
                "text_source": "openfda",
                "text_sha256": c.letter.text_sha256,
                "chars": len(c.letter.text),
                "openfda_chars": len(c.letter.text),
                "pdf_chars": None,
                "redactions": 0,
                "openfda_redactions": 0,
                "ocr_pages": 0,
                "pages": None,
                "fully_redacted_pages": None,
                "usable": True,
            }
        )
        for lid, c in canonical().items()
    ]
    (man / "extraction-2026-10-05.jsonl").write_text("\n".join(quality) + "\n")
    (man / "references-2026-10-05.jsonl").write_text(
        "".join(r.model_dump_json() + "\n" for v in silver().values() for r in v)
    )
    for f in MANIFESTS.glob("catalog-fda-guidance-*"):
        (man / f.name).write_bytes(f.read_bytes())
    monkeypatch.setattr(cli, "load_catalogs", lambda *_a, **_k: real_catalogs)
    src = tmp_path / "ls.json"
    src.write_text(json.dumps(export()))
    out = tmp_path / "gold" / "A1.jsonl"
    args = ["--manifest-dir", str(man), "--interim-dir", str(interim), "--out", str(out)]
    runner = CliRunner()
    res = runner.invoke(cli.app, ["annotate", "import", str(src), "--annotator-alias", "A1", *args])
    assert res.exit_code == 0, res.output
    golds = [GoldLetter.model_validate_json(x) for x in out.read_text().splitlines()]
    assert {g.letter_id for g in golds} == {A, B}
    assert "@" not in out.read_text()
    bad = runner.invoke(cli.app, ["annotate", "import", str(src), "--annotator-alias", "B7", *args])
    assert bad.exit_code == 1
    again = runner.invoke(
        cli.app, ["annotate", "import", str(src), "--annotator-alias", "A1", *args]
    )
    assert again.exit_code == 1  # an existing --out is never replaced silently
    assert "--force" in again.output
    forced = runner.invoke(
        cli.app, ["annotate", "import", str(src), "--annotator-alias", "A1", *args, "--force"]
    )
    assert forced.exit_code == 0, forced.output
    theirs = out.read_text().replace('"annotator":"A1"', '"annotator":"A2"')
    assert theirs != out.read_text()
    out.write_text(theirs)
    clash = runner.invoke(
        cli.app, ["annotate", "import", str(src), "--annotator-alias", "A1", *args, "--force"]
    )
    assert clash.exit_code == 1
    assert "annotator A2, not A1" in clash.output
    assert out.read_text() == theirs  # the other annotator's file is untouched
    out.write_text(theirs.replace('"annotator":"A2"', '"annotator":"A1"'))
    src.write_text("{not json")
    res = runner.invoke(cli.app, ["annotate", "import", str(src), "--annotator-alias", "A1", *args])
    assert res.exit_code == 1
    assert "Traceback" not in res.output
    src.write_text(json.dumps([{"data": {"letter_id": A}, "annotations": [{"result": [{}]}]}]))
    res = runner.invoke(cli.app, ["annotate", "import", str(src), "--annotator-alias", "A1", *args])
    assert res.exit_code == 1
    assert "annotate import:" in res.output
    t = export()
    t[0]["data"]["text_sha256"] = "0" * 64
    src.write_text(json.dumps(t))
    res = runner.invoke(cli.app, ["annotate", "import", str(src), "--annotator-alias", "A1", *args])
    assert res.exit_code == 1
    assert "text integrity" in res.output


def test_an_empty_export_is_refused() -> None:
    from crl_bench.annotation.importer import import_export, letter_ids_in

    with pytest.raises(AnnotationImportError, match="empty"):
        letter_ids_in([])
    with pytest.raises(AnnotationImportError, match="empty"):
        import_export([], {}, "A1", lambda t, o: [], {}, {})  # type: ignore[arg-type, return-value]


def test_cli_import_of_an_empty_export_refuses_and_writes_nothing(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from crl_bench.cli import app

    empty = tmp_path / "empty.json"
    empty.write_text("[]")
    out = tmp_path / "a1.jsonl"
    res = CliRunner().invoke(
        app, ["annotate", "import", str(empty), "--annotator-alias", "A1", "--out", str(out)]
    )
    assert res.exit_code == 1
    assert "empty" in res.output
    assert "Traceback" not in res.output
    assert not out.exists()
