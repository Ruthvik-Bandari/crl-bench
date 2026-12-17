"""AI-assisted silver labels and the human check (D-024), on synthetic letters only."""

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import crl_bench.cli as cli
from crl_bench.annotation import importer
from crl_bench.annotation.assist import merge
from crl_bench.annotation.freeze import (
    FreezeError,
    GoldError,
    freeze_silver,
    frozen_meta,
    labels_line,
    load_gold,
)
from crl_bench.annotation.importer import AnnotationImportError, import_export
from crl_bench.annotation.silver import (
    SilverError,
    build_silver,
    draw_check,
    load_check,
    subset_tasks,
    write_check,
)
from crl_bench.annotation.silver_check import check_report, suggestion_counts
from crl_bench.annotation.tasks import load_guidance_titles
from crl_bench.evaluation.retrieval_eval import load_dev_gold
from crl_bench.hashing import sha256_file
from crl_bench.references.resolve import Catalogs, resolve_text
from crl_bench.schemas import Category, GoldLetter
from tests.unit.test_annotation_assist import reviewed_export, sug, task
from tests.unit.test_annotation_import import MANIFESTS, A, canonical, silver
from tests.unit.test_split_freeze import EXPORT, Repo, dump, gold

runner = CliRunner()


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    return Repo(tmp_path)


@pytest.fixture
def assisted_task() -> dict[str, Any]:
    out, _ = merge([task()], {A: sug()})
    return out[0]


def silver_of(t: dict[str, Any], catalogs: Catalogs) -> GoldLetter:
    rows, _ = build_silver([t], canonical(), lambda x, on: resolve_text(x, on, catalogs))
    return rows[0]


def test_build_silver_matches_the_shown_suggestions(
    assisted_task: dict[str, Any], real_catalogs: Catalogs
) -> None:
    plain = copy.deepcopy(task())
    plain["data"]["letter_id"] = "crl-other"
    rows, rep = build_silver(
        [assisted_task, plain],
        {**canonical(), "crl-other": canonical()[A]},
        lambda x, on: resolve_text(x, on, real_catalogs),
    )
    assert rep.unassisted == ["crl-other"]
    assert (rep.letters, rep.deficiencies, rep.requests, rep.references) == (1, 3, 3, 2)
    g = rows[0]
    text = canonical()[A].letter.text
    assert (g.letter_id, g.annotator) == (A, "SILVER")
    d1, d2, d3 = g.deficiencies
    assert all(text[d.span.start : d.span.end] == d.quote for d in g.deficiencies)
    assert d1.primary_category is Category.PRODUCT_QUALITY
    assert [(r.text, r.source, r.origin) for r in d1.references] == [
        ("21 CFR 211.166", "named_in_letter", "ai_suggested"),
        ("21 CFR 211.68", "annotator_chosen", "ai_suggested"),
    ]
    assert len(d1.fda_requests) == 2
    assert d2.unreadable
    assert d1.note.startswith("E4")
    assert d3.primary_category is Category.FACILITY_INSPECTIONS


def test_build_silver_refuses_changed_text_and_overlaps(
    assisted_task: dict[str, Any], real_catalogs: Catalogs
) -> None:
    resolver = lambda x, on: resolve_text(x, on, real_catalogs)  # noqa: E731
    bad = copy.deepcopy(assisted_task)
    bad["data"]["text_sha256"] = "0" * 64
    with pytest.raises(SilverError, match="text integrity"):
        build_silver([bad], canonical(), resolver)
    over = copy.deepcopy(assisted_task)
    for r in over["predictions"][0]["result"]:
        if r.get("id") == "ast-d2" and r["type"] == "labels":
            r["value"]["start"] -= 3
    with pytest.raises(SilverError, match=r"overlaps|exact span"):
        build_silver([over], canonical(), resolver)
    with pytest.raises(SilverError, match="not a canonical letter"):
        build_silver([assisted_task], {}, resolver)


def test_draw_check_is_seeded_and_a_subset() -> None:
    ids = [f"crl-{i:03d}" for i in range(30)]
    a = draw_check(ids, 10, 7)
    assert a == draw_check(list(reversed(ids)), 10, 7)  # independent of input order
    assert a != draw_check(ids, 10, 8)
    assert len(set(a)) == 10
    assert set(a) <= set(ids)
    assert a == sorted(a)
    with pytest.raises(SilverError):
        draw_check(ids, 31, 7)


def test_check_manifest_is_ids_only_fixed_and_verified(repo: Repo) -> None:
    path, res = write_check(repo.man, EXPORT, n=4, seed=3)
    assert set(res["letter_ids"]) <= set(repo.sample_ids)
    assert path.name == f"silver-check-{EXPORT}.json"
    assert "text" not in path.read_text().lower().replace("letter_ids", "")
    assert write_check(repo.man, EXPORT, n=4, seed=3)[1] == res  # same inputs: unchanged
    with pytest.raises(SilverError, match="is fixed"):
        write_check(repo.man, EXPORT, n=4, seed=4)
    sp = repo.man / f"gold-sample-{EXPORT}.json"
    sp.write_text(sp.read_text() + " ")
    with pytest.raises(SilverError, match="different gold sample"):
        load_check(repo.man, EXPORT)


def test_subset_tasks_needs_every_check_letter_assisted(assisted_task: dict[str, Any]) -> None:
    assert subset_tasks([assisted_task], [A]) == [assisted_task]
    with pytest.raises(SilverError, match="missing"):
        subset_tasks([assisted_task], [A, "crl-x"])
    with pytest.raises(SilverError, match="without claude-assist-v1"):
        subset_tasks([task()], [A])


def test_importer_refuses_assisted_a2_even_for_a_check_manifest_letter(
    assisted_task: dict[str, Any],
    real_catalogs: Catalogs,
    monkeypatch: pytest.MonkeyPatch,
    repo: Repo,
) -> None:
    """D-024a dropped the human check: an assisted export is refused as A2 for every letter, also
    a check-manifest one (that letter can sit on the gold sample's double_annotate list)."""
    import inspect

    assert "check_letters" not in inspect.signature(import_export).parameters
    write_check(repo.man, EXPORT, n=3, seed=1)
    check_letter = load_check(repo.man, EXPORT)["letter_ids"][0]
    export = reviewed_export(assisted_task)
    export["data"]["letter_id"] = check_letter

    def imp(alias: Any, letter: str = check_letter) -> Any:
        return import_export(
            [{**export, "data": {**export["data"], "letter_id": letter}}],
            canonical(),
            alias,
            lambda t, on: resolve_text(t, on, real_catalogs),
            silver(),
            load_guidance_titles(MANIFESTS),
        )

    with pytest.raises(AnnotationImportError, match="cannot be imported as A2"):
        imp("A2")
    export["data"]["letter_id"] = A
    assert imp("A1", A)[0][0].annotator == "A1"  # A1 assisted imports stay allowed
    with pytest.raises(AnnotationImportError, match="cannot be imported as A2"):
        imp("A2", A)
    monkeypatch.setattr(importer, "PILOT_LETTERS", frozenset({A}))
    with pytest.raises(AnnotationImportError, match="pilot letter"):
        imp("A1", A)
    with pytest.raises(AnnotationImportError, match="cannot be imported as A2"):
        imp("A2", A)  # a pilot letter is refused as A2 too


# --- the check report and the freeze on the on-disk fixture ---------------------------------------


def silver_rows(repo: Repo) -> list[GoldLetter]:
    return repo.g(repo.sample_ids, "SILVER")


def reviewer(rows: list[GoldLetter], alias: str, ids: list[str]) -> list[GoldLetter]:
    return [r.model_copy(update={"annotator": alias}) for r in rows if r.letter_id in ids]


def test_suggestion_counts_accept_edit_delete_add(repo: Repo) -> None:
    lid = repo.sample_ids[0]
    s = gold(lid, repo.sha[lid], "SILVER")
    same = s.model_copy(update={"annotator": "A1"})
    assert suggestion_counts(s, same)["d_accepted"] == 1
    edited = gold(lid, repo.sha[lid], "A1", Category.NONCLINICAL)
    c = suggestion_counts(s, edited)
    assert (c["d_accepted"], c["d_edited"], c["d_deleted"], c["d_added"]) == (0, 1, 0, 0)
    gone = s.model_copy(update={"annotator": "A1", "deficiencies": []})
    c = suggestion_counts(s, gone)
    assert (c["d_deleted"], c["d_added"]) == (1, 0)
    c = suggestion_counts(gone.model_copy(update={"annotator": "SILVER"}), same)
    assert (c["d_deleted"], c["d_added"]) == (0, 1)


def make_report(repo: Repo, ids: list[str]) -> tuple[str, Path, Path, Path]:
    sv = silver_rows(repo)
    a1 = reviewer(sv, "A1", ids)
    a2 = [
        gold(g.letter_id, g.text_sha256, "A2", Category.NONCLINICAL) if i == 0 else g
        for i, g in enumerate(reviewer(sv, "A2", ids))
    ]
    paths = (
        dump(repo.tmp / "silver.jsonl", sv),
        dump(repo.tmp / "ca1.jsonl", a1),
        dump(repo.tmp / "ca2.jsonl", a2),
    )
    fam = {i: f"fam-{i}" for i in repo.sample_ids}
    text = check_report(
        sv,
        a1,
        a2,
        check_ids=ids,
        family_of=fam,
        shas={f"s{n}": sha256_file(p) for n, p in enumerate(paths)},
    )
    return text, *paths


def test_check_report_is_text_free_and_states_the_caveats(repo: Repo) -> None:
    ids = write_check(repo.man, EXPORT, n=3, seed=1)[1]["letter_ids"]
    text, *_ = make_report(repo, ids)
    assert "Labels: AI-assisted silver (D-024), not expert gold" in text
    assert "non-experts" in text
    assert "M1" in text
    assert "dropped" in text
    assert all(i in text for i in ids)
    assert "process for" not in text  # no letter text
    assert "| deficiencies | 3 | 2 | 1 | 0 | 0 |" in text  # A2 edited one category
    assert "Precision 1.000, recall 1.000, F1 1.000" in text
    assert "raw agreement 0.667" in text  # A2: 2 of 3 matched categories agree


def test_check_report_refuses_incomplete_reviewers(repo: Repo) -> None:
    ids = write_check(repo.man, EXPORT, n=3, seed=1)[1]["letter_ids"]
    sv = silver_rows(repo)
    with pytest.raises(SilverError, match="exactly the check sample"):
        check_report(
            sv, reviewer(sv, "A1", ids[:2]), reviewer(sv, "A2", ids), check_ids=ids,
            family_of={}, shas={},
        )  # fmt: skip
    with pytest.raises(SilverError, match="annotated by"):
        check_report(
            reviewer(sv, "A1", ids), reviewer(sv, "A1", ids), reviewer(sv, "A2", ids),
            check_ids=ids, family_of={}, shas={},
        )  # fmt: skip


def run_silver(repo: Repo, **over: Any) -> dict[str, Any]:
    ids = load_check(repo.man, EXPORT)["letter_ids"]
    text, silver_f, a1_f, a2_f = make_report(repo, ids)
    report = repo.tmp / "silver-check.md"
    report.write_text(text)
    args: dict[str, Any] = {
        "silver": silver_f,
        "check_a1": a1_f,
        "check_a2": a2_f,
        "check_report": report,
        "version": "v1",
        "out_dir": repo.out,
        "manifest_dir": repo.man,
        "interim_dir": repo.interim,
        "export": EXPORT,
        "codebook": repo.codebook,
    }
    args.update(over)
    return freeze_silver(**args)


def test_freeze_silver_writes_silver_meta_and_loads(repo: Repo) -> None:
    write_check(repo.man, EXPORT, n=3, seed=1)
    dev = dump(repo.tmp / "dev.jsonl", repo.g(repo.dev[:2], "SILVER"))
    meta = run_silver(repo, dev_gold=dev)
    assert meta["label_source"] == "ai_assisted_silver"
    assert meta["check_report_sha256"] == sha256_file(repo.tmp / "silver-check.md")
    assert meta["counts"]["test_gold_letters"] == len(repo.sample_ids)
    assert meta["counts"]["check_letters"] == 3
    assert "adjudication" not in meta
    on_disk = json.loads((repo.out / "v1" / "gold-v1.meta.json").read_text())
    assert on_disk == meta
    assert (repo.out / "v1" / "check" / "A1.jsonl").is_file()
    test = load_gold("v1", "test", gold_dir=repo.out, manifest_dir=repo.man)
    assert {g.annotator for g in test} == {"SILVER"}
    assert len(load_gold("v1", "dev", gold_dir=repo.out, manifest_dir=repo.man)) == 2
    assert labels_line(test, frozen_meta("v1", repo.out)) == (
        "Labels: AI-assisted silver (D-024), not expert gold"
    )
    with pytest.raises(FreezeError, match="already frozen"):
        run_silver(repo)


def test_freeze_silver_refusals(repo: Repo) -> None:
    write_check(repo.man, EXPORT, n=3, seed=1)
    ids = load_check(repo.man, EXPORT)["letter_ids"]
    short = dump(repo.tmp / "short.jsonl", silver_rows(repo)[:-1])
    with pytest.raises(FreezeError, match="exactly the gold sample"):
        run_silver(repo, silver=short)
    human = dump(repo.tmp / "human.jsonl", repo.g(repo.sample_ids))
    with pytest.raises(FreezeError, match="not annotated by SILVER"):
        run_silver(repo, silver=human)
    one = dump(repo.tmp / "one.jsonl", reviewer(silver_rows(repo), "A1", ids[:1]))
    with pytest.raises(FreezeError, match="exactly the check sample"):
        run_silver(repo, check_a1=one)
    run_silver(repo, version="v9")  # builds the files the next case tampers with
    stale = repo.tmp / "stale.md"
    stale.write_text("a report of other files\n")
    with pytest.raises(FreezeError, match="was not made from this silver file"):
        run_silver(repo, check_report=stale)
    with pytest.raises(FreezeError, match="does not exist"):
        run_silver(repo, check_report=repo.tmp / "none.md")
    in_test = dump(repo.tmp / "dev-bad.jsonl", repo.g(repo.sample_ids[:1], "SILVER"))
    with pytest.raises(FreezeError, match="not in the dev split"):
        run_silver(repo, dev_gold=in_test)


def test_a_silver_dev_file_is_accepted_wherever_dev_gold_is(repo: Repo) -> None:
    f = dump(repo.tmp / "dev-silver.jsonl", repo.g(repo.dev[:2], "SILVER"))
    got = load_dev_gold(gold_version=None, dev_gold_path=f, manifest_dir=repo.man, export=EXPORT)
    assert {g.annotator for g in got} == {"SILVER"}
    assert labels_line(got) == f"Labels: {AI_LINE}"  # D-024a: every silver file is AI-only
    human = repo.g(repo.dev[:2])
    assert labels_line(human).startswith("Labels: human gold")


def test_labels_line_by_annotators_without_a_frozen_meta(repo: Repo) -> None:
    ai1 = repo.g(repo.dev[:2], "AI1")
    assert labels_line(ai1) == f"Labels: {AI_LINE}"
    assert labels_line(repo.g(repo.dev[:2], "A1") + repo.g(repo.dev[2:3], "A2")).startswith(
        "Labels: human gold"
    )
    with pytest.raises(GoldError, match=r"\['A1', 'SILVER'\]"):
        labels_line(repo.g(repo.dev[:1], "SILVER") + repo.g(repo.dev[1:2], "A1"))
    with pytest.raises(GoldError, match="AI2"):
        labels_line(repo.g(repo.dev[:1], "AI2") + repo.g(repo.dev[1:2], "A2"))


def test_labels_line_honours_the_frozen_meta_over_annotators() -> None:
    assert labels_line([], {"label_source": "ai_assisted_silver"}) == (
        "Labels: AI-assisted silver (D-024), not expert gold"
    )
    assert labels_line([], {"label_source": "ai_only_silver"}) == f"Labels: {AI_LINE}"


# --- CLI ------------------------------------------------------------------------------------------


def test_cli_silver_sample_check_and_freeze(repo: Repo) -> None:
    common = ["--manifest-dir", str(repo.man), "--export", EXPORT]
    res = runner.invoke(cli.app, ["annotate", "silver-sample", "--n", "3", "--seed", "1", *common])
    assert res.exit_code == 0, res.output
    ids = load_check(repo.man, EXPORT)["letter_ids"]
    assert all(i in res.output for i in ids)
    _, silver_f, a1_f, a2_f = make_report(repo, ids)
    out = repo.tmp / "reports" / "silver-check.md"
    res = runner.invoke(
        cli.app,
        ["annotate", "silver-check", "--silver", str(silver_f), "--a1", str(a1_f),
         "--a2", str(a2_f), "--out", str(out), *common],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    assert "Labels: AI-assisted silver" in out.read_text()
    base = ["gold", "freeze", "--version", "v1", "--out", str(repo.out),
            "--manifest-dir", str(repo.man), "--interim-dir", str(repo.interim),
            "--codebook", str(repo.codebook), "--export", EXPORT]  # fmt: skip
    silver_args = ["--silver", str(silver_f), "--check-a1", str(a1_f), "--check-a2", str(a2_f),
                   "--check-report", str(out)]  # fmt: skip
    mixed = runner.invoke(cli.app, [*base, *silver_args, "--a1", str(a1_f)])
    assert mixed.exit_code == 1
    assert "excludes" in mixed.output
    none = runner.invoke(cli.app, base)
    assert none.exit_code == 1
    assert "--silver" in none.output
    res = runner.invoke(cli.app, [*base, *silver_args])
    assert res.exit_code == 0, res.output
    assert "AI-assisted silver (D-024)" in res.output
    assert "git tag gold-v1" in res.output


def test_cli_export_check_tasks_and_assist_silver_need_ignored_paths(
    repo: Repo, assisted_task: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = write_check(repo.man, EXPORT, n=3, seed=1)[1]["letter_ids"]
    tasks = []
    for i in ids:
        t = copy.deepcopy(assisted_task)
        t["data"]["letter_id"] = i
        tasks.append(t)
    src = repo.tmp / "assist" / "sample-assisted.json"
    src.parent.mkdir()
    src.write_text(json.dumps([*tasks, {**tasks[0], "data": {"letter_id": "crl-extra"}}]))
    out = repo.tmp / "assist" / "check-A1.json"
    monkeypatch.setattr(cli, "ASSIST_DIR", repo.tmp / "assist")
    args = ["annotate", "export-tasks", "--split", "check", "--assisted-from", str(src),
            "--out", str(out), "--manifest-dir", str(repo.man), "--export", EXPORT]  # fmt: skip
    monkeypatch.setattr(cli, "git_ignored", lambda _p: False)
    assert runner.invoke(cli.app, args).exit_code == 1
    assert not out.exists()
    monkeypatch.setattr(cli, "git_ignored", lambda _p: True)
    res = runner.invoke(cli.app, args)
    assert res.exit_code == 0, res.output
    assert sorted(t["data"]["letter_id"] for t in json.loads(out.read_text())) == ids
    assert runner.invoke(cli.app, args[:4]).exit_code == 1  # --split check needs --assisted-from
    silver_out = repo.tmp / "gold" / "silver.jsonl"
    monkeypatch.setattr(cli, "git_ignored", lambda _p: False)
    res = runner.invoke(
        cli.app, ["annotate", "assist-silver", "--tasks", str(src), "--out", str(silver_out)]
    )
    assert res.exit_code == 1
    assert not silver_out.exists()


# --- D-024 amendment: AI-only labels --------------------------------------------------------------

AI_LINE = "AI-only silver (D-024 amendment), no human validation"


def test_build_silver_alias_ai1(assisted_task: dict[str, Any], real_catalogs: Catalogs) -> None:
    rows, _ = build_silver(
        [assisted_task], canonical(), lambda x, on: resolve_text(x, on, real_catalogs), "AI1"
    )
    assert rows[0].annotator == "AI1"
    assert all(r.origin == "ai_suggested" for d in rows[0].deficiencies for r in d.references)


def make_ai_report(repo: Repo, ids: list[str]) -> tuple[str, Path, Path, Path]:
    sv = silver_rows(repo)
    ai1 = reviewer(sv, "AI1", ids)
    ai2 = [
        gold(g.letter_id, g.text_sha256, "AI2", Category.NONCLINICAL) if i == 0 else g
        for i, g in enumerate(reviewer(sv, "AI2", ids))
    ]
    paths = (
        dump(repo.tmp / "silver.jsonl", sv),
        dump(repo.tmp / "cai1.jsonl", ai1),
        dump(repo.tmp / "cai2.jsonl", ai2),
    )
    text = check_report(
        sv, ai1, ai2, check_ids=ids, family_of={i: f"fam-{i}" for i in repo.sample_ids},
        shas={f"s{n}": sha256_file(p) for n, p in enumerate(paths)},
    )  # fmt: skip
    return text, *paths


def test_ai_check_report_never_says_human_for_ai_reviewers(repo: Repo) -> None:
    ids = write_check(repo.man, EXPORT, n=3, seed=1)[1]["letter_ids"]
    text, *_ = make_ai_report(repo, ids)
    assert f"Labels: {AI_LINE}" in text
    assert "AI-only labels: no human validation (D-024 amendment)" in text
    assert "same model family as the labeler" in text
    assert "are not Claude" in text
    assert "AI-to-AI agreement, not accuracy" in text
    assert "AI reviewer" in text
    assert (
        "Every metric computed against these labels is agreement with AI-only silver labels, "
        "not accuracy."
    ) in text
    for bad in ("non-expert human", "non-experts", "A1", "A2", "careful non-expert"):
        assert bad not in text
    assert "| deficiencies | 3 | 2 | 1 | 0 | 0 |" in text
    assert "## Agreement of silver with each AI annotator" in text
    assert "quality" not in text.lower()
    pair = text.split("## AI1 against AI2")[1].split("## Caveats")[0]
    assert "(UNREADABLE pairs excluded: 0)" in pair
    human, *_ = make_report(repo, ids)
    assert "non-expert human reviewer" in human
    assert "AI reviewer" not in human


def test_check_report_refuses_mixed_or_wrong_aliases(repo: Repo) -> None:
    ids = write_check(repo.man, EXPORT, n=3, seed=1)[1]["letter_ids"]
    sv = silver_rows(repo)
    for a, b in (("A1", "AI2"), ("AI1", "A2"), ("AI2", "AI1"), ("SILVER", "A2")):
        with pytest.raises(SilverError, match=r"A1 and A2 \(human\) or AI1 and AI2"):
            check_report(
                sv, reviewer(sv, a, ids), reviewer(sv, b, ids), check_ids=ids,
                family_of={}, shas={},
            )  # fmt: skip


def run_ai_freeze(repo: Repo) -> dict[str, Any]:
    ids = load_check(repo.man, EXPORT)["letter_ids"]
    text, silver_f, c1, c2 = make_ai_report(repo, ids)
    report = repo.tmp / "silver-check-ai.md"
    report.write_text(text)
    return freeze_silver(
        silver=silver_f, check_a1=c1, check_a2=c2, check_report=report, version="v1",
        out_dir=repo.out, manifest_dir=repo.man, interim_dir=repo.interim, export=EXPORT,
        codebook=repo.codebook,
    )  # fmt: skip


def test_freeze_silver_with_ai_checks_records_ai_only(repo: Repo) -> None:
    write_check(repo.man, EXPORT, n=3, seed=1)
    meta = run_ai_freeze(repo)
    assert meta["label_source"] == "ai_only_silver"
    assert meta["label_source_statement"] == f"Labels: {AI_LINE}"
    assert meta["annotator_aliases"] == ["AI1", "AI2", "SILVER"]
    assert (repo.out / "v1" / "check" / "AI1.jsonl").is_file()
    test = load_gold("v1", "test", gold_dir=repo.out, manifest_dir=repo.man)
    assert labels_line(test, frozen_meta("v1", repo.out)) == f"Labels: {AI_LINE}"


def test_t4_header_after_an_ai_only_freeze_says_ai_only_and_discloses(repo: Repo) -> None:
    from crl_bench.annotation.silver import AI_DISCLOSURE
    from crl_bench.evaluation.t4 import gold_label

    write_check(repo.man, EXPORT, n=3, seed=1)
    run_ai_freeze(repo)
    test = load_gold("v1", "test", gold_dir=repo.out, manifest_dir=repo.man)
    got = gold_label(test, "v1", repo.out)
    assert got == f"{len(test)} letters; Labels: {AI_LINE}. {AI_DISCLOSURE}"
    assert gold_label([], "v1", repo.out) == "none (model inputs only)"


def test_freeze_silver_refuses_mixed_check_aliases(repo: Repo) -> None:
    write_check(repo.man, EXPORT, n=3, seed=1)
    ids = load_check(repo.man, EXPORT)["letter_ids"]
    mixed = dump(repo.tmp / "mixed.jsonl", reviewer(silver_rows(repo), "AI2", ids))
    with pytest.raises(FreezeError, match=r"A1 and A2 \(human\) or AI1 and AI2"):
        run_silver(repo, check_a2=mixed)  # A1 + AI2


def test_cli_ai_check_report_and_freeze(repo: Repo) -> None:
    common = ["--manifest-dir", str(repo.man), "--export", EXPORT]
    write_check(repo.man, EXPORT, n=3, seed=1)
    ids = load_check(repo.man, EXPORT)["letter_ids"]
    _, silver_f, c1, c2 = make_ai_report(repo, ids)
    out = repo.tmp / "reports" / "silver-check.md"
    res = runner.invoke(
        cli.app,
        ["annotate", "silver-check", "--silver", str(silver_f), "--check1", str(c1),
         "--check2", str(c2), "--out", str(out), *common],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    assert f"Labels: {AI_LINE}" in out.read_text()
    res = runner.invoke(
        cli.app,
        ["gold", "freeze", "--version", "v1", "--out", str(repo.out), "--interim-dir",
         str(repo.interim), "--codebook", str(repo.codebook), "--silver", str(silver_f),
         "--check-a1", str(c1), "--check-a2", str(c2), "--check-report", str(out), *common],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    assert "AI-only silver (D-024 amendment)" in res.output


def test_cli_assist_silver_rejects_unknown_alias(repo: Repo) -> None:
    res = runner.invoke(
        cli.app,
        ["annotate", "assist-silver", "--tasks", "x.json", "--out", "y.jsonl", "--alias", "A1"],
    )
    assert res.exit_code == 1
    assert "SILVER, AI1 or AI2" in res.output


def test_assist_merge_accepts_a_ten_letter_task_subset() -> None:
    tasks = [task(), {**task(), "data": {**task()["data"], "letter_id": "crl-other"}}]
    out, rep = merge(tasks, {A: sug()})
    assert [t["data"]["letter_id"] for t in out] == [A, "crl-other"]
    assert rep.assisted == [A]
    assert rep.rule_based == ["crl-other"]


LOG_A, LOG_B, LOG_C = "crl-nda214429-20201112", "crl-bla761427-20251212", "crl-nda210605-20200304"


def write_log(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifest = path.with_name("gold-sample.json")
    manifest.write_text(json.dumps({"letter_ids": [LOG_A, LOG_B, LOG_C]}))
    return path


def log_row(**over: Any) -> dict[str, Any]:
    return {"letter_id": LOG_A, "def": 1, "action": "edit_category", "rule": "E5",
            "decision": "accepted", **over}  # fmt: skip


def review_cli(log: Path, out: Path) -> Any:
    return runner.invoke(
        cli.app,
        ["annotate", "silver-review-report", "--log", str(log), "--out", str(out),
         "--sample-manifest", str(log.with_name("gold-sample.json"))],
    )  # fmt: skip


def test_review_report_counts_and_never_prints_rationales(tmp_path: Path) -> None:
    prose = "the sponsor quoted SECRET PROSE"
    log = write_log(
        tmp_path / "log.jsonl",
        [
            log_row(rationale=prose),
            log_row(decision="rejected", rationale=prose),
            log_row(letter_id=LOG_B, action="delete", rule="S2-request"),
            log_row(letter_id=LOG_B, action="delete", rule="S2-request", rationale=prose),
            log_row(
                letter_id=LOG_C,
                action="consistency",
                rule="E9",
                **{"def": "letter"},
                decision="rejected",
            ),
        ],
    )
    out = tmp_path / "reports" / "silver-review-log.md"
    res = review_cli(log, out)
    assert res.exit_code == 0, res.output
    text = out.read_text()
    assert "SECRET" not in text
    assert "SECRET" not in res.output
    assert "- proposals: 5; accepted 3; rejected 2; accept rate 0.600" in text
    assert "| delete | 2 | 2 | 0 | 1.000 |" in text
    assert "| edit_category | 2 | 1 | 1 | 0.500 |" in text
    assert "| E9 | 1 | 0 | 1 | 0.000 |" in text
    assert f"| {LOG_B} | 2 | 2 | 0 | 1.000 |" in text
    assert "AI-only labels: no human validation (D-024 amendment)" in text
    assert sha256_file(log) in text


def test_review_report_refuses_bad_rows(tmp_path: Path) -> None:
    for bad in (
        log_row(rule="the letter says the process is inadequate"),
        # Anish's repro: hyphen-joined prose passes a "no spaces" guard
        log_row(letter_id="Hepatotoxicity-observed-in-Study-301", rule="QTc-prolongation:450ms"),
        log_row(letter_id="crl-nda999999-20990101"),  # well formed, not in the gold sample
        log_row(action="rewrite_everything"),
        log_row(rule="R3"),  # not a codebook rule nor one the real log uses
        log_row(**{"def": "free text about the letter"}),
        log_row(**{"def": 0}),
        log_row(decision="maybe"),
        {"letter_id": LOG_A},
    ):
        log = write_log(tmp_path / "bad.jsonl", [bad])
        res = review_cli(log, tmp_path / "o.md")
        assert res.exit_code == 1, bad
        assert "inadequate" not in res.output
        assert "Traceback" not in res.output
        assert not (tmp_path / "o.md").exists()


def test_review_report_accepts_every_real_shaped_row(tmp_path: Path) -> None:
    from crl_bench.annotation.silver_review import ACTIONS, RULES, load_log

    rows = [
        log_row(action=a, rule=r, **{"def": d})
        for a, r, d in zip(ACTIONS, RULES, [1, "letter", 11, 2, 3, 4, 5], strict=False)
    ]
    log = write_log(tmp_path / "ok.jsonl", rows)
    got = load_log(log, {LOG_A, LOG_B, LOG_C})
    assert len(got) == len(rows)
