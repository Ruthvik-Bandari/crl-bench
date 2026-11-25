"""Offline render, the text-free scored fixture, report-from-fixture and missing runs."""

from __future__ import annotations

import csv
import json
from dataclasses import astuple
from pathlib import Path

import pytest
from typer.testing import CliRunner

from crl_bench.cli import app
from crl_bench.hashing import cache_key
from crl_bench.pilot import (
    OfflineIncompleteError,
    build_scored,
    discover_model_version,
    expected_pilot_runs,
    render_report,
    run_pilot,
    run_pilot_offline,
)
from crl_bench.pilot_scored import (
    SCHEMA_VERSION,
    FixtureError,
    dumps_fixture,
    fixture_name,
    loads_fixture,
    render_scored,
)
from crl_bench.references.resolve import Catalogs
from crl_bench.runs.cache import CacheError, ResponseCache
from crl_bench.runs.missing import ExpectedRun, missing_runs
from crl_bench.runs.store import RunStore
from crl_bench.schemas import Condition, RunRecord, Task
from tests.unit.test_pilot import (
    LETTER_MARKER,
    MODEL_MARKER,
    VERSION,
    FakePilotProvider,
    _cfg,
    _letters,
)

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "data" / "fixtures"
EXPORT = "2026-10-05"


def _online(tmp_path: Path, catalogs: Catalogs, n: int = 4):  # type: ignore[no-untyped-def]
    chosen, texts = _letters(n)
    store = RunStore(tmp_path / "runs")
    run = run_pilot(FakePilotProvider(), _cfg(), chosen, texts, store, 1, progress=None)
    return chosen, texts, store, run


def test_offline_render_equals_online_with_no_provider(
    tmp_path: Path, real_catalogs: Catalogs
) -> None:
    chosen, texts, store, run = _online(tmp_path, real_catalogs)
    online = render_report(run, real_catalogs, EXPORT, 5)
    off = run_pilot_offline(_cfg(), chosen, texts, store, 1)  # no provider argument at all
    assert off.model_version == VERSION  # taken from the cached records
    assert render_report(off, real_catalogs, EXPORT, 5) == online
    assert dumps_fixture(build_scored(off, real_catalogs, EXPORT, 5)) == dumps_fixture(
        build_scored(run, real_catalogs, EXPORT, 5)
    )


def test_offline_refuses_an_incomplete_cache_and_names_the_items(
    tmp_path: Path, real_catalogs: Catalogs
) -> None:
    chosen, texts, store, _run = _online(tmp_path, real_catalogs, n=2)
    more, more_texts = _letters(3)
    with pytest.raises(OfflineIncompleteError, match=rf"{more[2].letter_id} \(T1, trial 0\)"):
        run_pilot_offline(_cfg(), more, more_texts, store, 1)
    empty = RunStore(tmp_path / "empty")
    with pytest.raises(OfflineIncompleteError, match="no cached T1 records"):
        run_pilot_offline(_cfg(), chosen, texts, empty, 1)
    # a missing T2+T3 record is named too
    victim = next(iter(_run.t23_records.values()))
    store.cache.path_for(victim.key).unlink()
    with pytest.raises(OfflineIncompleteError, match=rf"{victim.key.item_id} \(T2\+T3"):
        run_pilot_offline(_cfg(), chosen, texts, store, 1)


def test_fixture_is_text_free_round_trips_and_renders_the_same(
    tmp_path: Path, real_catalogs: Catalogs
) -> None:
    _chosen, _texts, _store, run = _online(tmp_path, real_catalogs)
    fx = build_scored(run, real_catalogs, EXPORT, 5)
    text = dumps_fixture(fx)
    assert LETTER_MARKER not in text
    assert MODEL_MARKER not in text
    assert "invented by the model" not in text
    assert "Deficiency one" not in text  # no quote text; offsets only
    rows = [json.loads(ln) for ln in text.splitlines()]
    t1 = [r for r in rows if r["row"] == "record" and r["task"] == "T1"]
    assert t1
    assert all({"tier", "flags", "start", "end"} == set(q) for r in t1 for q in r["quotes"])
    assert {"1", "0"} <= {q["tier"] for r in t1 for q in r["quotes"]}
    assert loads_fixture(text) == fx
    assert render_scored(loads_fixture(text)) == render_report(run, real_catalogs, EXPORT, 5)


def test_loads_fixture_rejects_bad_input() -> None:
    with pytest.raises(FixtureError, match="no meta row"):
        loads_fixture("")
    with pytest.raises(FixtureError, match="unknown row kind"):
        loads_fixture('{"row":"bogus"}\n')
    assert SCHEMA_VERSION == 1


def test_report_from_fixture_command(tmp_path: Path, real_catalogs: Catalogs) -> None:
    _chosen, _texts, _store, run = _online(tmp_path, real_catalogs)
    fx = tmp_path / fixture_name("fake", "t1_extraction.v2")
    fx.write_text(dumps_fixture(build_scored(run, real_catalogs, EXPORT, 5)), "utf-8")
    r = CliRunner().invoke(app, ["pilot", "report-from-fixture", str(fx)])
    assert r.exit_code == 0, r.output
    assert r.stdout == render_report(run, real_catalogs, EXPORT, 5)
    bad = CliRunner().invoke(app, ["pilot", "report-from-fixture", str(tmp_path / "nope.jsonl")])
    assert bad.exit_code == 1


COMMITTED = sorted(FIXTURES.glob("pilot-scored-*.jsonl"))


def test_committed_fixtures_exist() -> None:
    assert [p.name for p in COMMITTED] == [
        "pilot-scored-ollama-crl-qwen2.5-14b-16k-t1v1.jsonl",
        "pilot-scored-ollama-crl-qwen2.5-14b-16k-t1v2.jsonl",
    ]


@pytest.mark.parametrize("path", COMMITTED, ids=lambda p: p.name)
def test_committed_fixture_reproduces_the_committed_report(path: Path) -> None:
    """CI check: no letters, runs, catalogs or Ollama; output equals the report byte for byte."""
    stem = path.stem.removeprefix("pilot-scored-")
    model, _, t1 = stem.rpartition("-t1")
    report = REPO / "reports" / (f"pilot-{model}.md" if t1 == "v1" else f"pilot-{model}-t1{t1}.md")
    r = CliRunner().invoke(app, ["pilot", "report-from-fixture", str(path)])
    assert r.exit_code == 0, r.output
    assert r.stdout.encode() == report.read_bytes()


_FORBIDDEN_KEYS = {"quote", "summary", "raw_response", "letter_text", "text", "deficiency_text"}


@pytest.mark.parametrize("path", COMMITTED, ids=lambda p: p.name)
def test_committed_fixture_is_text_free(path: Path) -> None:
    """No letter text and no model prose: only identifiers, numbers, labels and short reasons."""
    for line in path.read_text("utf-8").splitlines():
        row = json.loads(line)
        assert not _FORBIDDEN_KEYS & set(row)
        for r in row.get("references") or []:
            assert len(r["raw"]) <= 120  # the one allowed model string, as in the audit CSV
        for q in row.get("quotes") or []:
            assert set(q) == {"tier", "flags", "start", "end"}
        for key, value in row.items():
            if isinstance(value, str) and key not in {"reason"}:
                assert len(value) <= 130, (key, value[:50])
            if key == "reason":
                assert len(value) <= 130


def test_missing_runs_absent_error_and_complete(tmp_path: Path, real_catalogs: Catalogs) -> None:
    chosen, _texts, store, run = _online(tmp_path, real_catalogs, n=2)
    ids = [c.letter_id for c in chosen]
    exp = expected_pilot_runs(ids, "fake", VERSION, 2, store.cache)  # trial 1 was never run
    miss = missing_runs(exp, store.cache)
    assert {m.trial for m in miss} == {1}
    assert {m.reason for m in miss} == {"absent"}
    assert len(miss) == len(exp) // 2
    assert (
        missing_runs(
            expected_pilot_runs(ids, "fake", VERSION, 1, store.cache, texts=_texts), store.cache
        )
        == []
    )
    # an error record sitting in a cache counts as missing, with its own reason
    t1 = next(r for r in run.t1_records.values())
    err_cache = ResponseCache(tmp_path / "errcache")
    err_cache.put(t1.model_copy(update={"status": "error", "raw_response": None}))
    e = ExpectedRun(
        t1.key.item_id,
        Task.T1_EXTRACTION,
        Condition.CLOSED_BOOK,
        "fake",
        0,
        VERSION,
        t1.key.prompt_sha256,
    )
    [m] = missing_runs([e], err_cache)
    assert m.reason == "error"
    # format_failure and refusal are completed runs, not missing
    ff = RunRecord.model_validate(
        {**t1.model_dump(mode="json"), "status": "format_failure", "raw_response": "x"}
    )
    ok_cache = ResponseCache(tmp_path / "ffcache")
    ok_cache.put(ff)
    assert missing_runs([e], ok_cache) == []
    # a prompt sha narrows the match; a full RunKey matches on its cache key
    other = ExpectedRun(e.item_id, e.task, e.condition, "fake", 0, VERSION, "0" * 64)
    assert [x.reason for x in missing_runs([other], ok_cache)] == ["absent"]
    assert missing_runs([t1.key], ok_cache) == []
    assert missing_runs([], ok_cache) == []
    # a stale model version or an edited input is missing, even with the same item and trial
    stale = ExpectedRun(
        e.item_id, e.task, e.condition, "fake", 0, "fake:1b@sha256:new", t1.key.prompt_sha256
    )
    assert [x.reason for x in missing_runs([stale], ok_cache)] == ["absent"]
    edited = ExpectedRun(
        e.item_id, e.task, e.condition, "fake", 0, VERSION, t1.key.prompt_sha256, "0" * 64
    )
    assert [x.reason for x in missing_runs([edited], ok_cache)] == ["absent"]
    assert missing_runs([ExpectedRun(*[*astuple(e)[:7], t1.key.input_sha256])], ok_cache) == []


def test_stale_version_in_cache_is_reported_missing_and_discovery_refuses_several(
    tmp_path: Path, real_catalogs: Catalogs
) -> None:
    chosen, _texts, store, run = _online(tmp_path, real_catalogs, n=2)
    ids = [c.letter_id for c in chosen]
    new = "fake:1b@sha256:fffffffffff1"
    exp = expected_pilot_runs(ids, "fake", new, 1, store.cache)  # the cache only has VERSION
    miss = missing_runs(exp, store.cache)
    assert len(miss) == len(ids)  # the T1 runs; no T2+T3 items are derivable for a new version
    assert {m.task for m in miss} == {Task.T1_EXTRACTION}
    # a second cached version makes discovery refuse (shared guard of `pilot --offline`)
    t1 = next(iter(run.t1_records.values()))
    k2 = t1.key.model_copy(update={"model_version": new})
    store.cache.put(t1.model_copy(update={"key": k2, "cache_key": cache_key(k2)}))
    with pytest.raises(OfflineIncompleteError, match="several model versions"):
        discover_model_version(store.cache, "fake", run.t1_template, ids)


def test_iter_records_counts_invalid_but_skips_old_layout_silently(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "c")
    (tmp_path / "c" / "aa").mkdir(parents=True)
    (tmp_path / "c" / "aa" / "bad.json").write_text("{not json", "utf-8")
    assert cache.invalid_files() == [tmp_path / "c" / "aa" / "bad.json"]
    assert list(cache.iter_records()) == []
    with pytest.raises(CacheError):
        list(cache.iter_records(strict=True))


def test_runs_missing_command(tmp_path: Path, real_catalogs: Catalogs) -> None:
    chosen, _texts, store, run = _online(tmp_path, real_catalogs, n=2)
    sel = tmp_path / "sel.json"
    sel.write_text(
        json.dumps(
            {
                "letter_ids": [c.letter_id for c in chosen],
                "strata": {c.letter_id: "approved/pdf" for c in chosen},
            }
        ),
        "utf-8",
    )
    victim = next(iter(run.t23_records.values()))
    store.cache.path_for(victim.key).unlink()
    out = tmp_path / "missing.csv"
    r = CliRunner().invoke(
        app,
        ["runs", "missing", "--pilot", str(sel), "--model", "fake", "--runs-dir",
         str(tmp_path / "runs"), "--out", str(out)],
    )  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "missing 1 (absent 1, error 0)" in r.stdout
    with out.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [(x["item_id"], x["task"], x["reason"]) for x in rows] == [
        (victim.key.item_id, "T2", "absent")
    ]
    default = CliRunner().invoke(
        app,
        ["runs", "missing", "--pilot", str(sel), "--model", "fake", "--runs-dir",
         str(tmp_path / "runs")],
    )  # fmt: skip
    assert (tmp_path / "runs" / "missing-fake-t1v2.csv").is_file(), default.output
