"""Claude-assisted annotation (D-023) on synthetic letters only: merge, import, statistics."""

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import crl_bench.cli as cli
from crl_bench.annotation import importer
from crl_bench.annotation.assist import (
    MODEL_ASSIST,
    AssistError,
    LetterSuggestions,
    load_suggestions,
    locate,
    merge,
)
from crl_bench.annotation.assist_stats import compute_stats, render
from crl_bench.annotation.importer import AnnotationImportError, import_export
from crl_bench.annotation.tasks import load_guidance_titles
from crl_bench.references.resolve import Catalogs, resolve_text
from tests.unit.test_annotation_import import (
    MANIFESTS,
    A,
    canonical,
    silver,
)

D1_END = "Justify the proposed acceptance criterion for impurity B."
D1_REQS = ["Submit 12-month stability data for three batches.", D1_END]


def suggestion_row(text_sha256: str) -> dict[str, Any]:
    return {
        "letter_id": A,
        "text_sha256": text_sha256,
        "suggester": "claude-assist-v1",
        "abstain": False,
        "deficiencies": [
            {
                "start_anchor": "1. The stability",
                "end_anchor": D1_END,
                "requests": D1_REQS,
                "primary_category": "product_quality",
                "secondary_category": None,
                "unreadable": False,
                "references": [
                    {"text": "21 CFR 211.166", "source": "named_in_letter"},
                    {"text": "21 CFR 211.68", "source": "annotator_chosen"},
                ],
                "note": "E4: spans a page break.",
            },
            {
                "start_anchor": "2. The sterility",
                "end_anchor": "(b) (4) (b) (4).",
                "requests": [],
                "primary_category": "product_quality",
                "unreadable": True,
                "references": [],
                "note": "E3",
            },
            {
                "start_anchor": "3. The inspection",
                "end_anchor": "observations.",
                "requests": ["Resolve the Form 483\nobservations."],
                "primary_category": "facility_inspections",
                "references": [],
            },
        ],
    }


def task() -> dict[str, Any]:
    letter = canonical()[A].letter
    return {
        "data": {
            "text": letter.text,
            "letter_id": A,
            "text_sha256": letter.text_sha256,
            "presegment_mode": "numbered",
            "presegment_version": "presegmenter-v2",
        },
        "predictions": [{"model_version": "presegmenter-v2", "result": []}],
    }


def sug(**over: Any) -> LetterSuggestions:
    row = suggestion_row(canonical()[A].letter.text_sha256)
    row.update(over)
    return LetterSuggestions.model_validate(row)


def test_locate_spans_and_requests() -> None:
    text = canonical()[A].letter.text
    located, dropped, _ = locate(text, sug())
    assert dropped == []
    d1, d2, d3 = located
    assert text[d1.start : d1.end].startswith("1. The stability")
    assert text[d1.start : d1.end].endswith(D1_END)
    assert [text[a:b] for a, b in d1.requests] == D1_REQS
    assert d1.end <= d2.start < d2.end <= d3.start


def bad(i: int, **over: Any) -> dict[str, Any]:
    rows = suggestion_row(canonical()[A].letter.text_sha256)["deficiencies"]
    rows[i].update(over)
    return {"deficiencies": rows}


@pytest.mark.parametrize(
    ("over", "reason"),
    [
        (bad(1, start_anchor="no such anchor"), "start_anchor not found"),
        (bad(1, end_anchor="no such end"), "end_anchor not found"),
        (bad(1, secondary_category="product_quality"), "codebook field rules"),
        (bad(1, primary_category="bogus"), "codebook field rules"),
        (bad(1, references=[{"text": "x", "source": "named_in_letter"}] * 4), "field rules"),
        (bad(1, start_anchor="1. The stability"), "not found after the previous"),  # out of order
    ],
)
def test_bad_suggestion_is_dropped_with_reason_and_no_text(
    over: dict[str, Any], reason: str
) -> None:
    located, dropped, _ = locate(canonical()[A].letter.text, sug(**over))
    assert len(located) == 2
    assert len(dropped) == 1
    assert dropped[0].index == "2"
    assert reason in dropped[0].reason
    assert "sterility" not in dropped[0].reason


def test_span_starting_on_page_furniture_is_dropped() -> None:
    over = bad(0, start_anchor="Reference ID: 1000001", end_anchor="Page 2")
    located, dropped, _ = locate(canonical()[A].letter.text, sug(**over))
    assert [(d.index, d.reason) for d in dropped] == [("1", "span edge on a page header or footer")]
    assert len(located) == 2


def test_unlocatable_request_drops_only_the_request() -> None:
    rows = suggestion_row(canonical()[A].letter.text_sha256)["deficiencies"]
    rows[2]["requests"] = ["Resolve the Form 483\nobservations.", "Fix the roof."]
    located, dropped, _ = locate(canonical()[A].letter.text, sug(deficiencies=rows))
    assert len(located) == 3
    assert [(d.index, d.reason) for d in dropped] == [("3.2", "request not inside its span")]


def test_hash_mismatch_is_refused() -> None:
    with pytest.raises(AssistError, match="refusing to merge"):
        merge([task()], {A: sug(text_sha256="0" * 64)})


def test_merge_keeps_data_and_lists_rule_based_letters() -> None:
    other = copy.deepcopy(task())
    other["data"]["letter_id"] = "crl-other"
    base = [task(), other]
    out, rep = merge(copy.deepcopy(base), {A: sug(), "crl-ghost": sug(letter_id="crl-ghost")})
    assert out[0]["data"] == base[0]["data"]
    assert out[0]["meta"] == {"assist": MODEL_ASSIST}
    assert "meta" not in out[1]
    assert out[0]["predictions"][0]["model_version"] == MODEL_ASSIST
    assert out[1] == base[1]
    assert (rep.assisted, rep.rule_based, rep.unknown) == ([A], ["crl-other"], ["crl-ghost"])
    results = out[0]["predictions"][0]["result"]
    rels = [r for r in results if r["type"] == "relation"]
    assert len(rels) == 3
    ids = {r["id"] for r in results if "id" in r}
    assert all(r["from_id"] in ids and r["to_id"] in ids for r in rels)
    refs = next(r for r in results if r["from_name"] == "references")
    assert refs["value"]["text"] == [
        "21 CFR 211.166 | named_in_letter",
        "21 CFR 211.68 | annotator_chosen",
    ]


def test_load_suggestions_rejects_bad_lines(tmp_path: Path) -> None:
    f = tmp_path / "s.jsonl"
    f.write_text('{"letter_id": "x"}\n')
    with pytest.raises(AssistError, match="line 1"):
        load_suggestions(f)
    row = json.dumps(suggestion_row("0" * 64))
    f.write_text(row + "\n" + row + "\n")
    with pytest.raises(AssistError, match="twice"):
        load_suggestions(f)


def reviewed_export(merged: dict[str, Any]) -> dict[str, Any]:
    """A1 accepts d1, edits d2 (shorter span, other category), deletes d3, adds one deficiency."""
    pred = merged["predictions"][0]["result"]
    text = merged["data"]["text"]

    def mine(r: dict[str, Any]) -> dict[str, Any]:
        return {**copy.deepcopy(r), "origin": "manual"}

    keep = [mine(r) for r in pred if r.get("id", "").endswith(("d1", "-r1-1", "-r1-2"))]
    keep += [mine(r) for r in pred if r["type"] == "relation" and r["to_id"] == "ast-d1"]
    for r in pred:
        if r.get("id") == "ast-d2":
            e = mine(r)
            if e["from_name"] == "primary_category":
                e["value"]["choices"] = ["regulatory_administrative"]
            e["value"]["end"] -= 1
            if "text" in e["value"] and isinstance(e["value"]["text"], str):
                e["value"]["text"] = text[e["value"]["start"] : e["value"]["end"]]
            keep.append(e)
    start = text.index("Within one year")
    end = text.index("application.\n", start) + len("application.")
    quote = text[start:end]
    for name, kind, value in [
        ("deficiency", "labels", {"labels": ["DEFICIENCY"]}),
        ("primary_category", "choices", {"choices": ["regulatory_administrative"]}),
    ]:
        keep.append(
            {
                "id": "new1",
                "from_name": name,
                "to_name": "text",
                "type": kind,
                "origin": "manual",
                "value": {"start": start, "end": end, "text": quote, **value},
            }
        )
    keep.sort(key=lambda r: r["type"] == "relation")  # not needed by LS; keeps ids first
    return {
        "data": merged["data"],
        "predictions": [1],  # a real export lists prediction ids
        "meta": merged["meta"],
        "annotations": [{"was_cancelled": False, "result": keep}],
    }


@pytest.fixture
def assisted(real_catalogs: Catalogs) -> tuple[dict[str, Any], dict[str, Any], Callable[..., Any]]:
    out, _ = merge([task()], {A: sug()})
    export = reviewed_export(out[0])

    def run(exp: dict[str, Any]) -> Any:
        return import_export(
            [exp],
            canonical(),
            "A1",
            lambda t, on: resolve_text(t, on, real_catalogs),
            silver(),
            load_guidance_titles(MANIFESTS),
        )

    return out[0], export, run


def test_assisted_export_imports_without_rule_based_origins(
    assisted: tuple[dict[str, Any], dict[str, Any], Callable[..., Any]],
) -> None:
    _, export, run = assisted
    golds, skipped = run(export)
    assert skipped == 0
    d1, d2, d3 = golds[0].deficiencies
    assert d1.primary_category.value == "product_quality"
    # No rule-based prediction was shown, so none is "accepted" (assist-stats measures Claude).
    assert [(r.text, r.origin) for r in d1.references] == [
        ("21 CFR 211.166", "annotator_added"),
        ("21 CFR 211.68", "annotator_added"),
    ]
    assert len(d1.fda_requests) == 2
    assert d2.primary_category.value == "regulatory_administrative"
    assert d3.primary_category.value == "regulatory_administrative"


def test_assisted_task_without_rule_based_proposals_still_imports(
    monkeypatch: pytest.MonkeyPatch,
    assisted: tuple[dict[str, Any], dict[str, Any], Callable[..., Any]],
) -> None:
    _, export, run = assisted
    # A letter the pre-segmenter proposes nothing for: only Claude's predictions were shown.
    monkeypatch.setattr("crl_bench.annotation.importer.build_prediction", lambda *_a, **_k: None)
    golds, _ = run(export)
    assert all(r.origin == "annotator_added" for r in golds[0].deficiencies[0].references)


def test_stats_counts_and_is_text_free(
    assisted: tuple[dict[str, Any], dict[str, Any], Callable[..., Any]],
) -> None:
    merged, export, run = assisted
    golds, _ = run(export)
    stats = compute_stats([export], [merged], {A: sug()}, {A: golds[0]})
    c = stats.per_letter[A]
    assert (c["d_suggested"], c["d_unchanged"], c["d_edited"], c["d_deleted"], c["d_added"]) == (
        3,
        1,
        1,
        1,
        1,
    )
    assert (c["r_suggested"], c["r_unchanged"], c["r_deleted"], c["r_added"]) == (3, 2, 1, 0)
    assert (c["primary_kept"], c["primary_changed"]) == (1, 1)
    assert (c["ref_accepted"], c["ref_edited"], c["ref_deleted"], c["ref_added"]) == (2, 0, 0, 0)
    assert (c["annotator_added_claude"], c["annotator_added_total"]) == (2, 2)
    report = render(stats)
    text = canonical()[A].letter.text
    assert A in report
    assert "21 CFR" not in report
    assert not any(line in report for line in text.splitlines() if len(line) > 12)


def test_cli_merge_requires_ignored_out_and_stats_writes_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    assisted: tuple[dict[str, Any], dict[str, Any], Callable[..., Any]],
) -> None:
    _, export, _ = assisted
    tasks_f, sug_f = tmp_path / "tasks.json", tmp_path / "s.jsonl"
    tasks_f.write_text(json.dumps([task()]))
    sug_f.write_text(json.dumps(suggestion_row(canonical()[A].letter.text_sha256)) + "\n")
    out = tmp_path / "assist" / "out.json"
    monkeypatch.setattr(cli, "ASSIST_DIR", tmp_path / "assist")
    runner = CliRunner()
    args = ["annotate", "assist-merge", "--tasks", str(tasks_f), "--suggestions", str(sug_f)]
    monkeypatch.setattr(cli, "git_ignored", lambda _p: False)
    res = runner.invoke(cli.app, [*args, "--out", str(out)])
    assert res.exit_code == 1
    assert not out.exists()
    monkeypatch.setattr(cli, "git_ignored", lambda _p: True)
    res = runner.invoke(cli.app, [*args, "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert json.loads(out.read_text())[0]["predictions"][0]["model_version"] == MODEL_ASSIST
    exp_f, rep = tmp_path / "ls.json", tmp_path / "r" / "assist.md"
    exp_f.write_text(json.dumps([export]))
    res = runner.invoke(
        cli.app,
        ["annotate", "assist-stats", "--export", str(exp_f), "--suggestions", str(sug_f),
         "--tasks", str(out), "--out", str(rep)],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    assert "| **all** | 3 | 1 | 1 | 1 | 1 |" in rep.read_text()


def test_abstain_note_rules_and_prediction() -> None:
    text = canonical()[A].letter.text
    base = {"abstain": True, "deficiencies": []}
    for over in (
        {},  # note missing
        {"abstain_note": "no prefix"},
        {"abstain_note": "ABSTAIN: x", "deficiencies": [{}]},
        {"abstain": False, "abstain_note": "ABSTAIN: x"},
        {"surprise": 1},
    ):
        with pytest.raises(ValueError):  # noqa: PT011
            sug(**{**base, **over})
    ok = sug(**base, abstain_note="ABSTAIN: the letter is incomplete.")
    out, rep = merge([task()], {A: ok})
    assert rep.assisted == [A]
    res = out[0]["predictions"][0]["result"]
    assert res == [
        {
            "id": "ast-abstain",
            "from_name": "ABSTAIN",
            "to_name": "text",
            "type": "textarea",
            "value": {"text": ["ABSTAIN: the letter is incomplete."]},
        }
    ]
    assert text  # synthetic letter unchanged


def test_import_refuses_assisted_export_as_a2_or_pilot(
    assisted: tuple[dict[str, Any], dict[str, Any], Callable[..., Any]],
    real_catalogs: Catalogs,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, export, _ = assisted

    def imp(alias: Any, exp: dict[str, Any]) -> Any:
        return import_export(
            [exp],
            canonical(),
            alias,
            lambda t, on: resolve_text(t, on, real_catalogs),
            silver(),
            load_guidance_titles(MANIFESTS),
        )

    with pytest.raises(AnnotationImportError, match="cannot be imported as A2"):
        imp("A2", export)
    monkeypatch.setattr(importer, "PILOT_LETTERS", frozenset({A}))
    with pytest.raises(AnnotationImportError, match="pilot letter"):
        imp("A1", export)


def test_assist_merge_refuses_task_files_outside_assist_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "git_ignored", lambda _p: True)
    monkeypatch.setattr(cli, "ASSIST_DIR", tmp_path / "annotation" / "assist")
    tasks_f, sug_f = tmp_path / "annotation" / "tasks" / "sample.json", tmp_path / "s.jsonl"
    tasks_f.parent.mkdir(parents=True)
    tasks_f.write_text(json.dumps([task()]))
    sug_f.write_text(json.dumps(suggestion_row(canonical()[A].letter.text_sha256)) + "\n")
    before = tasks_f.read_text()
    for out in (tasks_f, tasks_f.with_name("double.json")):
        res = CliRunner().invoke(
            cli.app,
            ["annotate", "assist-merge", "--tasks", str(tasks_f), "--suggestions", str(sug_f),
             "--out", str(out)],
        )  # fmt: skip
        assert res.exit_code == 1
        assert not tasks_f.with_name("double.json").exists()
    assert tasks_f.read_text() == before


@pytest.mark.parametrize(
    ("over", "reason"),
    [
        (bad(1, end_anchor="(b) (4)"), "end_anchor matched"),
        (bad(1, start_anchor="The "), "start_anchor matched"),
    ],
)
def test_ambiguous_anchor_is_placed_at_first_match_with_warning(
    over: dict[str, Any], reason: str
) -> None:
    located, dropped, warns = locate(canonical()[A].letter.text, sug(**over))
    assert dropped == []
    assert len(located) == 3
    assert [(w.index, reason in w.reason, "placed at first" in w.reason) for w in warns] == [
        ("2", True, True)
    ]
    _, report = merge([task()], {A: sug(**over)})
    assert len(report.warnings) == 1


def test_ambiguous_request_is_placed_at_first_match_with_warning() -> None:
    rows = suggestion_row(canonical()[A].letter.text_sha256)["deficiencies"]
    rows[1]["requests"] = ["(b) (4)"]
    located, dropped, warns = locate(canonical()[A].letter.text, sug(deficiencies=rows))
    assert dropped == []
    assert len(located[1].requests) == 1
    assert [(w.index, "request matched" in w.reason) for w in warns] == [("2.1", True)]


def test_stats_read_shown_predictions_and_report_drops(
    assisted: tuple[dict[str, Any], dict[str, Any], Callable[..., Any]],
) -> None:
    merged, export, run = assisted
    golds, _ = run(export)
    # The suggestions file now holds an extra deficiency that failed at merge: still counted.
    rows = suggestion_row(canonical()[A].letter.text_sha256)["deficiencies"]
    rows.append({**rows[2], "start_anchor": "nope"})
    stats = compute_stats([export], [merged], {A: sug(deficiencies=rows)}, {A: golds[0]})
    assert stats.dropped == {A: (1, 1)}
    assert stats.per_letter[A]["d_suggested"] == 3
    assert "## Suggestions dropped at merge" in render(stats)
    assert "## Ambiguous anchors" in render(stats)
    # A suggestions file that lost a deficiency after the merge is refused, not silently used.
    with pytest.raises(AssistError, match="changed after the merge"):
        compute_stats([export], [merged], {A: sug(deficiencies=rows[:2])}, {A: golds[0]})
