from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

import crl_bench.runs.matrix as matrix_mod
from crl_bench.annotation.freeze import GoldError
from crl_bench.cli import app
from crl_bench.evaluation.retrieval_eval import RetrievalEvalError
from crl_bench.hashing import cache_key
from crl_bench.pilot import OfflineIncompleteError
from crl_bench.prompts import load_prompt
from crl_bench.providers.config import ModelConfig
from crl_bench.runs.cache import ResponseCache
from crl_bench.runs.matrix import (
    MatrixError,
    TestGateError,
    load_matrix,
    output_schemas,
    plan_matrix,
    resolve_letters,
)
from crl_bench.runs.report import records_of
from crl_bench.runs.runner import build_key
from crl_bench.runs.store import RunStore
from crl_bench.schemas import (
    Category,
    CitationStatus,
    Condition,
    ExtractionOutput,
    GoldDeficiency,
    GoldLetter,
    GoldReference,
    RunMatrix,
    RunRecord,
    Task,
)
from crl_bench.schemas import CharSpan as Span

EXPORT = "2026-10-05"
VERSION = "fake:1b@sha256:abc123abc123"
REPO = Path(__file__).resolve().parents[2]
SHA = "a" * 64


def _spec(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "t",
        "split": "dev",
        "letters": "pilot",
        "tasks": ["T1", "T2"],
        "t23_inputs": ["model"],
        "conditions": ["closed_book"],
        "models": ["m"],
        "trials": 3,
    }
    return {**base, **over}


def test_committed_matrices_load_and_hash_the_file() -> None:
    import hashlib

    path = REPO / "configs" / "runs.yaml"
    for name in ("smoke-dev", "dev", "test"):
        m, sha = load_matrix(path, name)
        assert m.name == name
        assert sha == hashlib.sha256(path.read_bytes()).hexdigest()
    smoke, _ = load_matrix(path, "smoke-dev")
    assert (smoke.letters, smoke.trials, smoke.corpus) == ("pilot", 3, "v1")
    with pytest.raises(MatrixError, match="no matrix"):
        load_matrix(path, "nope")


def test_t4_matrix_validates_and_oracle_on_model_inputs_is_refused() -> None:
    m = RunMatrix.model_validate(
        _spec(tasks=["T1", "T2", "T4"], conditions=["closed_book", "retrieval"], corpus="v1")
    )
    assert "T4" in m.tasks
    assert (m.prompts.T4_closed, m.prompts.T4_rag) == (
        "t4_remediation_closed.v1",
        "t4_remediation_rag.v1",
    )
    with pytest.raises(ValidationError, match="oracle runs on gold inputs only"):
        RunMatrix.model_validate(
            _spec(tasks=["T4"], conditions=["oracle"], corpus="v1", t23_inputs=["model"])
        )


def test_rejects_test_with_pilot_gold_or_all() -> None:
    for letters in ("pilot", "gold", "all"):
        with pytest.raises(ValidationError, match="test split cannot use"):
            RunMatrix.model_validate(_spec(split="test", letters=letters, gold="v1"))


def test_rejects_dev_with_sample_or_unannotated() -> None:
    for letters in ("sample", "unannotated"):
        with pytest.raises(ValidationError, match="dev split cannot use"):
            RunMatrix.model_validate(_spec(letters=letters))


def test_rejects_oracle_with_only_model_inputs() -> None:
    with pytest.raises(ValidationError, match="gold inputs only"):
        RunMatrix.model_validate(_spec(conditions=["closed_book", "oracle"], corpus="v1"))


def test_rejects_retrieval_without_corpus_and_all_without_flag() -> None:
    with pytest.raises(ValidationError, match="corpus"):
        RunMatrix.model_validate(_spec(conditions=["retrieval"]))
    with pytest.raises(ValidationError, match="allow_unannotated_dev"):
        RunMatrix.model_validate(_spec(letters="all"))
    RunMatrix.model_validate(_spec(letters="all", allow_unannotated_dev=True))


# --- split gating ---------------------------------------------------------------------------


def _manifests(tmp_path: Path) -> Path:
    man = tmp_path / "man"
    man.mkdir()
    (man / f"split-{EXPORT}.json").write_text(
        json.dumps({"letter_ids": {"dev": ["D1", "D2", "D3"], "test": ["T1", "T2", "T3"]}})
    )
    (man / f"gold-sample-{EXPORT}.json").write_text(json.dumps({"letter_ids": ["D3", "T1"]}))
    (man / f"pilot-selection-{EXPORT}.json").write_text(json.dumps({"letter_ids": ["D1", "D2"]}))
    return man


def _gold(letter_id: str, *quotes: str) -> GoldLetter:
    ref = GoldReference(
        text="21 CFR 314.50",
        source="named_in_letter",
        origin="annotator_added",
        status=CitationStatus.RESOLVED,
        targets=["21 CFR 314.50"],
    )
    defs = [
        GoldDeficiency(
            span=Span(start=0, end=len(q)),
            quote=q,
            primary_category=Category.PRODUCT_QUALITY,
            unreadable=False,
            references=[ref],
        )
        for q in quotes
    ]
    return GoldLetter(letter_id=letter_id, text_sha256=SHA, annotator="A1", deficiencies=defs)


def _resolve(m: RunMatrix, man: Path, *, tag: bool = True) -> matrix_mod.ResolvedLetters:
    return resolve_letters(
        m, manifest_dir=man, gold_dir=man / "gold", export=EXPORT, tag_exists=lambda _t: tag
    )


def _frozen(monkeypatch: pytest.MonkeyPatch, golds: list[GoldLetter] | None) -> None:
    def fake(version: str, split: str, **kw: Any) -> list[GoldLetter]:
        assert split == "test"
        if golds is None:
            raise GoldError("no frozen gold")
        return golds

    monkeypatch.setattr(matrix_mod, "load_gold", fake)


def _test_matrix(**over: Any) -> RunMatrix:
    return RunMatrix.model_validate(
        _spec(split="test", letters="sample", gold="v1", t23_inputs=["gold"], **over)
    )


def test_test_gate_refuses_without_frozen_gold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _frozen(monkeypatch, None)
    with pytest.raises(TestGateError, match="does not load"):
        _resolve(_test_matrix(), _manifests(tmp_path))


def test_test_gate_refuses_without_tag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _frozen(monkeypatch, [_gold("T1", "q")])
    with pytest.raises(TestGateError, match="gold-v1"):
        _resolve(_test_matrix(), _manifests(tmp_path), tag=False)


def test_test_gate_passes_with_both_and_unannotated_is_disjoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    man = _manifests(tmp_path)
    _frozen(monkeypatch, [_gold("T1", "q")])
    sample = _resolve(_test_matrix(), man)
    assert sample.letter_ids == ["T1"]
    assert [g.letter_id for g in sample.golds] == ["T1"]
    rest = _resolve(
        RunMatrix.model_validate(
            _spec(split="test", letters="unannotated", gold="v1", t23_inputs=["model"])
        ),
        man,
    )
    assert rest.letter_ids == ["T2", "T3"]
    assert not set(rest.letter_ids) & set(sample.letter_ids)


def test_dev_run_refuses_test_and_gold_sample_letters(tmp_path: Path) -> None:
    man = _manifests(tmp_path)
    gold_file = tmp_path / "dev.jsonl"
    for ids, bad in ((["D1", "T2"], "T2"), (["D1", "D3"], "D3")):
        gold_file.write_text("".join(_gold(i, "q").model_dump_json() + "\n" for i in ids))
        m = RunMatrix.model_validate(
            _spec(letters="gold", dev_gold=str(gold_file), t23_inputs=["gold"])
        )
        with pytest.raises(RetrievalEvalError, match=bad):
            _resolve(m, man)


def test_dev_pilot_letters_resolve(tmp_path: Path) -> None:
    got = _resolve(RunMatrix.model_validate(_spec()), _manifests(tmp_path))
    assert got.letter_ids == ["D1", "D2"]


# --- plan_matrix ----------------------------------------------------------------------------


def _cfg() -> ModelConfig:
    return ModelConfig(
        name="m", provider="openai_compatible", base_url="http://localhost:1/v1", model="m"
    )


def _put(
    cache: ResponseCache,
    task: Task,
    item_id: str,
    trial: int,
    prompt: str,
    raw: str = "{}",
    version: str = VERSION,
    status: str = "ok",
    fields: dict[str, str] | None = None,
    cfg: ModelConfig | None = None,
) -> None:
    key = build_key(
        cfg or _cfg(),
        load_prompt(prompt),
        task,
        Condition.CLOSED_BOOK,
        item_id,
        fields or {"x": "y"},
        version,
        trial,
        None,
        ExtractionOutput,
    )
    now = datetime.now(UTC)
    cache.put(
        RunRecord(
            key=key,
            cache_key=cache_key(key),
            status=status,  # type: ignore[arg-type]
            raw_response=raw,
            started_at=now,
            finished_at=now,
        )
    )


T1_RAW = ExtractionOutput.model_validate(
    {"deficiencies": [{"quote": "q1", "summary": "s"}, {"quote": "q2", "summary": "s"}]}
).model_dump_json()
T1 = "t1_extraction.v2"


def _plan(m: RunMatrix, cache: ResponseCache, **kw: Any) -> matrix_mod.MatrixPlan:
    kw.setdefault("model_versions", {"m": VERSION})
    kw.setdefault("bundles", {})
    kw.setdefault("schemas", output_schemas({"m": _cfg()}))
    kw.setdefault("cfgs", {"m": _cfg()})
    return plan_matrix(m, ["D1", "D2"], cache, **kw)


def test_three_trials_are_three_distinct_cells(tmp_path: Path) -> None:
    m = RunMatrix.model_validate(_spec(tasks=["T1"]))
    plan = _plan(m, ResponseCache(tmp_path))
    assert len(plan.cells) == 6
    assert len({(c.item_id, c.trial) for c in plan.cells}) == 6
    assert len(plan.missing) == 6


def test_cached_trial_1_does_not_count_for_trial_2(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    _put(cache, Task.T1_EXTRACTION, "D1", 1, T1)
    plan = _plan(RunMatrix.model_validate(_spec(tasks=["T1"])), cache)
    cached = {(c.item_id, c.trial) for c in plan.cells if plan.cached(c)}
    assert cached == {("D1", 1)}


def test_error_record_counts_as_missing_error(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    _put(cache, Task.T1_EXTRACTION, "D1", 0, T1, status="error")
    plan = _plan(RunMatrix.model_validate(_spec(tasks=["T1"])), cache)
    first = next(c for c in plan.cells if (c.item_id, c.trial) == ("D1", 0))
    assert plan.missing[first] == "error"


def test_unknown_version_makes_every_cell_absent(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    for t in range(3):
        for letter in ("D1", "D2"):
            _put(cache, Task.T1_EXTRACTION, letter, t, T1)
    m = RunMatrix.model_validate(_spec(tasks=["T1"]))
    assert not _plan(m, cache).missing  # all cached under the right version
    plan = _plan(m, cache, model_versions={})
    assert len(plan.missing) == len(plan.cells) == 6


def test_a_record_of_another_output_schema_reads_as_absent(tmp_path: Path) -> None:
    """The runner keys on output_schema_sha256; the plan (dry-run, report, --offline) must too."""
    cache = ResponseCache(tmp_path)
    for t in range(3):
        for letter in ("D1", "D2"):
            _put(cache, Task.T1_EXTRACTION, letter, t, T1)
    m = RunMatrix.model_validate(_spec(tasks=["T1"]))
    same = output_schemas({"m": _cfg()})
    assert not _plan(m, cache, schemas=same).missing
    other = output_schemas({"m": _cfg().model_copy(update={"supports_json_schema": True})})
    assert other["m"][Task.T1_EXTRACTION] != same["m"][Task.T1_EXTRACTION]
    plan = _plan(m, cache, schemas=other)
    assert set(plan.missing.values()) == {"absent"}
    assert len(plan.missing) == len(plan.cells) == 6


def _json_cfg() -> ModelConfig:
    return _cfg().model_copy(update={"supports_json_schema": True})


def test_report_and_d_items_use_the_current_schema_record_of_a_slot(tmp_path: Path) -> None:
    """Old- and new-schema records in one slot: the report and the #d items take the new one,
    whichever sorts first by cache key."""
    old_raw = ExtractionOutput.model_validate(
        {"deficiencies": [{"quote": "old", "summary": "s"}]}
    ).model_dump_json()
    store = RunStore(tmp_path / "runs")
    _put(store.cache, Task.T1_EXTRACTION, "D1", 0, T1, raw=old_raw)
    _put(store.cache, Task.T1_EXTRACTION, "D1", 0, T1, raw=T1_RAW, cfg=_json_cfg())
    m = RunMatrix.model_validate(_spec())
    now = output_schemas({"m": _json_cfg()})
    t1_sha = load_prompt(T1).sha256
    recs = matrix_mod.t1_trial0_records(store.cache, m, {"m": VERSION}, t1_sha, schemas=now)
    assert recs["m"][("D1", 0)].raw_response == T1_RAW
    plan = _plan(m, store.cache, schemas=now)
    assert sorted({c.item_id for c in plan.cells if c.inputs == "d"}) == ["D1#d1", "D1#d2"]
    t1_cell = next(
        c for c in plan.cells if c.task is Task.T1_EXTRACTION and (c.item_id, c.trial) == ("D1", 0)
    )
    found, stale = records_of(store, [t1_cell])
    assert found[t1_cell].raw_response == T1_RAW
    assert stale[t1_cell] == 1
    # the old schema's view of the same cache: the old record, and the new one is stale
    was = output_schemas({"m": _cfg()})
    old_recs = matrix_mod.t1_trial0_records(store.cache, m, {"m": VERSION}, t1_sha, schemas=was)
    assert old_recs["m"][("D1", 0)].raw_response == old_raw


def test_d_cells_appear_only_after_t1_trial_0(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    m = RunMatrix.model_validate(_spec())
    plan = _plan(m, cache)
    assert [c for c in plan.cells if c.inputs == "d"] == []
    assert plan.pending_d == {"m": ["D1", "D2"]}
    _put(cache, Task.T1_EXTRACTION, "D1", 1, T1, raw=T1_RAW)  # trial 1 only: still no #d
    assert [c for c in _plan(m, cache).cells if c.inputs == "d"] == []
    _put(cache, Task.T1_EXTRACTION, "D1", 0, T1, raw=T1_RAW)
    plan = _plan(m, cache)
    d_ids = sorted({c.item_id for c in plan.cells if c.inputs == "d"})
    assert d_ids == ["D1#d1", "D1#d2"]
    assert plan.pending_d == {"m": ["D2"]}
    assert len([c for c in plan.cells if c.inputs == "d"]) == 6  # 2 items x 3 trials


def test_g_cells_come_from_gold_and_oracle_is_gold_only(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    _put(cache, Task.T1_EXTRACTION, "D1", 0, T1, raw=T1_RAW)
    m = RunMatrix.model_validate(
        _spec(
            letters="gold",
            dev_gold="x.jsonl",
            t23_inputs=["gold", "model"],
            conditions=["closed_book", "retrieval", "oracle"],
            corpus="v1",
            trials=1,
        )
    )
    golds = [_gold("D1", "a", "b"), _gold("D2", "c")]
    bundles = {("m", Condition.RETRIEVAL): {"D1#g1"}, ("m", Condition.ORACLE): {"D1#g1", "D2#g1"}}
    plan = _plan(m, cache, golds=golds, bundles=bundles)
    by = {
        (c.condition, c.inputs, c.item_id) for c in plan.cells if c.task is Task.T2_CLASSIFICATION
    }
    assert (Condition.CLOSED_BOOK, "g", "D1#g2") in by
    assert (Condition.RETRIEVAL, "g", "D1#g1") in by
    assert (Condition.RETRIEVAL, "g", "D1#g2") not in by  # no bundle: skipped
    assert not any(c is Condition.ORACLE and i == "d" for c, i, _ in by)
    assert (Condition.ORACLE, "g", "D2#g1") in by
    assert {s.reason for s in plan.skipped} == {
        "no bundle: run `crl-bench retrieval contexts --matrix t`"
    }
    assert Condition.RETRIEVAL in {s.condition for s in plan.skipped}
    # an item the contexts file skipped carries that file's reason, not "run contexts"
    why = {("m", Condition.RETRIEVAL): {"D1#g2": "the quote is empty"}}
    plan = _plan(m, cache, golds=golds, bundles=bundles, bundle_skips=why)
    reasons = {
        s.reason for s in plan.skipped if (s.item_id, s.condition) == ("D1#g2", Condition.RETRIEVAL)
    }
    assert reasons == {"no bundle: the quote is empty"}
    oracle = {s.reason for s in plan.skipped if s.condition is Condition.ORACLE}
    assert oracle == {"no bundle: run `crl-bench retrieval contexts --matrix t`"}


# --- the CLI --------------------------------------------------------------------------------


def test_dry_run_makes_no_provider_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import crl_bench.cli as cli
    import crl_bench.providers.openai_compatible as oc

    built: list[object] = []

    def boom(*a: object, **k: object) -> None:
        built.append(a)
        raise AssertionError("provider constructed")

    monkeypatch.setattr(oc.OpenAICompatibleProvider, "__init__", boom)
    monkeypatch.setattr(cli, "OpenAICompatibleProvider", oc.OpenAICompatibleProvider)
    man = _manifests(tmp_path)
    result = CliRunner().invoke(
        app,
        [
            "run",
            "--matrix",
            "smoke-dev",
            "--dry-run",
            "--manifest-dir",
            str(man),
            "--export",
            EXPORT,
            "--runs-dir",
            str(tmp_path / "runs"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert built == []
    assert "unknown" in result.output  # no cache: version unknown, every cell absent
    assert "billing ollama-crl-qwen2.5-14b-16k: local" in result.output


def test_offline_refuses_an_incomplete_cache_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import crl_bench.providers.openai_compatible as oc

    def boom(*a: object, **k: object) -> None:
        raise AssertionError("provider constructed")

    monkeypatch.setattr(oc.OpenAICompatibleProvider, "__init__", boom)
    args = [
        "run", "--matrix", "smoke-dev", "--offline", "--manifest-dir", str(_manifests(tmp_path)),
        "--export", EXPORT, "--runs-dir", str(tmp_path / "runs"),
        "--reports-dir", str(tmp_path / "reports"), "--contexts-dir", str(tmp_path / "ctx"),
    ]  # fmt: skip
    res = CliRunner().invoke(app, args)
    assert res.exit_code == 1
    assert "--offline needs a complete cache" in res.output
    assert len(res.output.strip().splitlines()) == 1
    assert not (tmp_path / "reports").exists()


def test_a_malformed_matrices_file_is_one_line(tmp_path: Path) -> None:
    bad = tmp_path / "runs.yaml"
    bad.write_text("smoke-dev: [unclosed\n")
    res = CliRunner().invoke(
        app, ["run", "--matrix", "smoke-dev", "--dry-run", "--matrix-path", str(bad)]
    )
    assert res.exit_code == 1
    assert "invalid YAML" in res.output
    assert "Traceback" not in res.output
    assert len(res.output.strip().splitlines()) == 1


def test_a_malformed_models_file_is_one_line(tmp_path: Path) -> None:
    bad = tmp_path / "models.yaml"
    bad.write_text("x: [unclosed\n")
    res = CliRunner().invoke(
        app, ["run", "--matrix", "smoke-dev", "--dry-run", "--models-path", str(bad)]
    )
    assert res.exit_code == 1
    assert "invalid YAML" in res.output
    assert len(res.output.strip().splitlines()) == 1


def test_the_unchecked_line_follows_the_versions_block(tmp_path: Path) -> None:
    res = CliRunner().invoke(
        app,
        ["run", "--matrix", "smoke-dev", "--dry-run", "--manifest-dir", str(_manifests(tmp_path)),
         "--export", EXPORT, "--runs-dir", str(tmp_path / "runs")],
    )  # fmt: skip
    lines = res.output.splitlines()
    assert lines[0].startswith("matrix smoke-dev")
    assert lines[1].lstrip().startswith("ollama-crl")  # the version entry is not split off
    assert lines[2].startswith("T1 inputs unchecked")


def test_unannotated_is_one_definition(tmp_path: Path) -> None:
    from crl_bench.runs.matrix import unannotated_test_letters

    man = _manifests(tmp_path)  # test letters T1, T2, T3; planned sample file holds D3 and T1
    assert unannotated_test_letters(man, EXPORT, ["T2"]) == ["T3"]  # minus gold T2 and planned T1


def test_dry_run_and_offline_are_exclusive(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["run", "--matrix", "smoke-dev", "--dry-run", "--offline"])
    assert result.exit_code != 0
    assert "exclusive" in result.output


def test_test_matrix_is_refused_by_the_cli(tmp_path: Path) -> None:
    man = _manifests(tmp_path)
    result = CliRunner().invoke(
        app,
        ["run", "--matrix", "test", "--dry-run", "--manifest-dir", str(man), "--export", EXPORT],
    )
    assert result.exit_code != 0
    assert "refused" in result.output


def test_t1_trial0_format_failure_leaves_d_pending(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    _put(cache, Task.T1_EXTRACTION, "D1", 0, T1, raw=T1_RAW, status="format_failure")
    plan = _plan(RunMatrix.model_validate(_spec()), cache)
    assert plan.pending_d == {"m": ["D1", "D2"]}
    assert [c for c in plan.cells if c.inputs == "d"] == []


def test_letters_all_resolves_only_with_the_c3_flag(tmp_path: Path) -> None:
    man = _manifests(tmp_path)
    (man / f"gold-sample-{EXPORT}.json").write_text(json.dumps({"letter_ids": ["T1"]}))
    with pytest.raises(ValidationError, match="allow_unannotated_dev"):
        RunMatrix.model_validate(_spec(letters="all"))
    m = RunMatrix.model_validate(_spec(letters="all", allow_unannotated_dev=True))
    assert _resolve(m, man).letter_ids == ["D1", "D2", "D3"]


def test_several_cached_versions_surface_instead_of_unknown(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs")
    _put(store.cache, Task.T1_EXTRACTION, "D1", 0, T1, version="fake:1b@sha256:aaa111")
    _put(store.cache, Task.T1_EXTRACTION, "D2", 0, T1, version="fake:1b@sha256:bbb222")
    m = RunMatrix.model_validate(_spec())
    with pytest.raises(OfflineIncompleteError, match="several model versions"):
        matrix_mod.dry_run(
            m,
            {"m": _cfg()},
            store,
            manifest_dir=_manifests(tmp_path),
            gold_dir=tmp_path,
            export=EXPORT,
            tag_exists=lambda _t: True,
        )


def test_dry_run_states_the_pending_d_bound(tmp_path: Path) -> None:
    plan = _plan(RunMatrix.model_validate(_spec()), ResponseCache(tmp_path))
    lines = matrix_mod.dry_run_lines(
        RunMatrix.model_validate(_spec()), plan, {"m": _cfg()}, {"m": VERSION}
    )
    assert any("pending #d T2 upper bound: 300 calls" in ln for ln in lines)


def test_test_matrix_refuses_redirected_inputs(tmp_path: Path) -> None:
    m = _test_matrix()
    with pytest.raises(TestGateError, match="defaults"):
        matrix_mod.require_default_inputs(
            m, manifest_dir=tmp_path, gold_dir=Path("data/gold"), export=EXPORT
        )
    matrix_mod.require_default_inputs(
        m, manifest_dir=Path("data/manifests"), gold_dir=Path("data/gold"), export=EXPORT
    )


def test_t1_trial0_tie_break_is_the_smallest_cache_key_in_any_order(tmp_path: Path) -> None:
    other = ExtractionOutput.model_validate(
        {"deficiencies": [{"quote": "only", "summary": "s"}]}
    ).model_dump_json()
    picked = []
    for n, order in enumerate(((("a", T1_RAW), ("b", other)), (("b", other), ("a", T1_RAW)))):
        cache = ResponseCache(tmp_path / str(n))
        for tag, raw in order:
            _put(cache, Task.T1_EXTRACTION, "D1", 0, T1, raw=raw, fields={"x": tag})
        m = RunMatrix.model_validate(_spec())
        recs = matrix_mod.t1_trial0_records(cache, m, {"m": VERSION}, load_prompt(T1).sha256)
        picked.append(recs["m"][("D1", 0)].cache_key)
    assert picked[0] == picked[1]
    assert picked[0] == min(r.cache_key for r in ResponseCache(tmp_path / "0").iter_records())


def test_test_t4_matrix_is_refused_by_the_cli_gate(tmp_path: Path) -> None:
    man = _manifests(tmp_path)
    result = CliRunner().invoke(
        app,
        ["run", "--matrix", "test-t4", "--dry-run", "--manifest-dir", str(man),
         "--export", EXPORT, "--runs-dir", str(tmp_path / "runs")],
    )  # fmt: skip
    assert result.exit_code != 0
    assert "refused" in result.output


def test_t4_matrices_load_and_smoke_dry_run_has_no_cells_and_builds_no_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import crl_bench.cli as cli_mod

    def boom(*_a: Any, **_k: Any) -> None:
        raise AssertionError("a provider was constructed in a dry run")

    monkeypatch.setattr(cli_mod, "OpenAICompatibleProvider", boom)
    path = REPO / "configs" / "runs.yaml"
    for name in ("smoke-dev-t4", "dev-t4", "test-t4"):
        m, _ = load_matrix(path, name)
        assert m.tasks == ["T4"]
        assert (m.prompts.T4_closed, m.prompts.T4_rag) == (
            "t4_remediation_closed.v1",
            "t4_remediation_rag.v1",
        )
    result = CliRunner().invoke(
        app,
        ["run", "--matrix", "smoke-dev-t4", "--dry-run", "--export", EXPORT,
         "--manifest-dir", str(_manifests(tmp_path)), "--runs-dir", str(tmp_path / "runs")],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "pending #d: " in result.output
    assert "absent" not in result.output  # no T4 cell exists before T1 trial 0 is cached
    assert "billing" in result.output
    assert "T4 #d cells await T1 trial 0" in result.output
    assert "run `crl-bench run --matrix smoke-dev` first" in result.output


def test_pending_d_bound_prices_each_task_at_its_own_budget(tmp_path: Path) -> None:
    cfg = ModelConfig(
        name="m", provider="openai_compatible", base_url="http://localhost:1/v1", model="m",
        price_in_per_mtok=1.0, price_out_per_mtok=2.0, context_window=8192,
        task_max_tokens={"T2": 1024, "T4": 2048},
    )  # fmt: skip
    m = RunMatrix.model_validate(_spec(tasks=["T2", "T4"]))
    plan = _plan(m, ResponseCache(tmp_path))
    lines = matrix_mod.dry_run_lines(m, plan, {"m": cfg}, {"m": VERSION})
    per = 2 * 25 * 3 * 1 * 2  # letters x deficiencies x trials x conditions x calls per cell
    want = sum(
        matrix_mod.cost_upper_bound(cfg, t, per) or 0.0
        for t in (Task.T2_CLASSIFICATION, Task.T4_REMEDIATION)
    )
    assert any(
        f"pending #d T2+T4 upper bound: {2 * per} calls, {want:.2f} USD" in ln for ln in lines
    )


def test_t4_cells_per_condition_oracle_gold_only(tmp_path: Path) -> None:
    m = RunMatrix.model_validate(
        _spec(
            tasks=["T4"],
            t23_inputs=["gold", "model"],
            letters="gold",
            dev_gold="g.jsonl",
            conditions=["closed_book", "oracle"],
            corpus="v1",
            trials=3,
        )
    )
    cache = ResponseCache(tmp_path)
    _put(cache, Task.T1_EXTRACTION, "D1", 0, T1, raw=T1_RAW)
    plan = _plan(
        m, cache, golds=[_gold("D1", "q")],
        bundles={("m", Condition.ORACLE): {"D1#g1": SHA}},
    )  # fmt: skip
    t4 = [c for c in plan.cells if c.task is Task.T4_REMEDIATION]
    assert {(c.condition, c.inputs) for c in t4} == {
        (Condition.CLOSED_BOOK, "g"),
        (Condition.CLOSED_BOOK, "d"),
        (Condition.ORACLE, "g"),
    }
    assert len({(c.item_id, c.condition, c.trial) for c in t4}) == len(t4)


def test_duplicate_model_aliases_are_rejected() -> None:
    with pytest.raises(ValidationError, match=r"duplicate model aliases: .*'m'"):
        RunMatrix.model_validate(_spec(models=["m", "m"]))
    RunMatrix.model_validate(_spec(models=["m", "n"]))


def test_duplicate_models_cli_override_is_refused(tmp_path: Path) -> None:
    res = CliRunner().invoke(
        app,
        ["run", "--matrix", "smoke-dev", "--dry-run", "--models",
         "ollama-crl-qwen2.5-14b-16k, ollama-crl-qwen2.5-14b-16k",
         "--manifest-dir", str(_manifests(tmp_path)), "--export", EXPORT,
         "--runs-dir", str(tmp_path / "runs")],
    )  # fmt: skip
    assert res.exit_code == 1
    assert "more than once" in res.output
    assert "Traceback" not in res.output


def test_test_run_checks_the_ignore_rule_before_any_call(tmp_path: Path) -> None:
    from crl_bench.runs.cli_support import run_matrix
    from crl_bench.runs.report import UnignoredOutputError

    def no_provider(alias: str) -> Any:
        raise AssertionError("a provider was constructed before the ignore check")

    runs = tmp_path / "runs"
    calls: list[Path] = []

    def not_ignored(p: Path) -> bool:
        calls.append(p)
        return False

    with pytest.raises(UnignoredOutputError, match="not git-ignored"):
        run_matrix(
            _test_matrix(), "0" * 64, {"m": _cfg()}, dry=False, offline=False, allow_paid=False,
            budget_usd=None, model_version=None, runs_dir=runs, manifest_dir=tmp_path,
            gold_dir=tmp_path, contexts_dir=tmp_path, interim_dir=tmp_path, corpus_dir=tmp_path,
            retrieval_config=tmp_path, reports_dir=tmp_path, export=EXPORT,
            tag_exists=lambda t: True, provider_factory=no_provider, echo=print,
            echo_err=print, is_ignored=not_ignored,
        )  # fmt: skip
    assert calls == [runs / "cache"]  # refused at the first path
    assert not runs.exists()


def _contexts(tmp_path: Path, *extra: str) -> Any:
    tmp_path.mkdir(exist_ok=True)
    return CliRunner().invoke(
        app,
        ["retrieval", "contexts", "--matrix", "smoke-dev", "--condition", "retrieval",
         "--manifest-dir", str(_manifests(tmp_path)), "--export", EXPORT,
         "--runs-dir", str(tmp_path / "runs"), "--corpus-dir", str(tmp_path / "corpus"), *extra],
    )  # fmt: skip


def test_contexts_model_outside_the_matrix_is_refused_without_models(tmp_path: Path) -> None:
    res = _contexts(tmp_path, "--model", "vllm-qwen2.5-14b")
    assert res.exit_code == 1
    assert "are not in matrix 'smoke-dev'" in res.output


def test_contexts_models_override_admits_another_alias(tmp_path: Path) -> None:
    res = _contexts(tmp_path, "--models", "vllm-qwen2.5-14b", "--model", "vllm-qwen2.5-14b")
    assert res.exit_code == 1
    assert "not in matrix" not in res.output
    assert "corpus v1: manifests or local text missing" in res.output  # past the model check


def test_contexts_models_override_refuses_duplicates_and_unknown_aliases(tmp_path: Path) -> None:
    res = _contexts(tmp_path, "--models", "vllm-qwen2.5-14b,vllm-qwen2.5-14b")
    assert res.exit_code == 1
    assert "more than once" in res.output
    res = _contexts(tmp_path / "unknown", "--models", "no-such-alias")
    assert res.exit_code == 1
    assert "unknown model aliases ['no-such-alias']" in res.output


def test_an_empty_models_override_is_refused_by_contexts_and_run(tmp_path: Path) -> None:
    res = _contexts(tmp_path, "--models", " , ")
    assert res.exit_code == 1
    assert "lists no model alias" in res.output
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    res = CliRunner().invoke(
        app,
        ["run", "--matrix", "smoke-dev", "--dry-run", "--models", " , ",
         "--manifest-dir", str(_manifests(run_dir)), "--export", EXPORT,
         "--runs-dir", str(run_dir / "runs")],
    )  # fmt: skip
    assert res.exit_code == 1
    assert "lists no model alias" in res.output
