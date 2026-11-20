"""The matrix executor (FakeProvider only: no network, no live model)."""

from __future__ import annotations

import json
import re
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from crl_bench.corpus.chunk import INDEX_VIEW_VERSION
from crl_bench.evaluation.retrieval_eval import LetterMeta
from crl_bench.pilot import load_letter_texts
from crl_bench.prompts import load_prompt
from crl_bench.providers.base import ChatRequest, ChatResponse, ProviderError
from crl_bench.providers.config import ModelConfig
from crl_bench.retrieval import BM25Retriever, ChunkStore
from crl_bench.runs.contexts import LoadedContexts, build_bundles
from crl_bench.runs.execute import (
    Budget,
    ExecuteError,
    execute_matrix,
    load_run_texts,
    plan_from_cache,
    write_reports,
)
from crl_bench.runs.matrix import output_schemas
from crl_bench.runs.runner import context_item
from crl_bench.runs.store import RunStore
from crl_bench.schemas import Condition, RetrievalConfig, RunMatrix, Task
from tests.conftest import BUNDLE_QUOTE as QUOTE
from tests.conftest import make_gold as _gold
from tests.unit.test_annotation_tasks import _repo

VERSION = "fake:1b@sha256:abc123abc123"
MARKER = "ZZ-QUOTE-TEXT-ZZ"
LETTER_MARKER = "ZZ-LETTER-TEXT-ZZ"
T2_OK = json.dumps(
    {
        "primary_category": "product_quality",
        "secondary_category": None,
        "confidence": 0.7,
        "references": [],
        "abstain_reason": None,
    }
)
T4_ACTION = "ZZ-ACTION-TEXT-ZZ"
T4_OK = json.dumps(
    {
        "status": "supported",
        "actions": [
            {
                "action": T4_ACTION,
                "basis": "model_inference",
                "citation_ids": [],
                "addresses_requests": [0],
            }
        ],
        "assumptions": [],
        "missing_information": [],
        "abstain_reason": None,
    }
)
T1_OK = json.dumps(
    {
        "deficiencies": [
            {"quote": f"{MARKER} one", "summary": "s", "fda_requests": []},
            {"quote": f"{MARKER} two", "summary": "s", "fda_requests": []},
        ],
        "abstain_reason": None,
    }
)


class Interrupted(BaseException):
    pass


class Fake:
    """Replies by task; counts completed calls; can fail or be interrupted on demand."""

    def __init__(self, t2: list[str] | None = None, interrupt_at: int | None = None) -> None:
        self.t2 = list(t2 or [])
        self.interrupt_at = interrupt_at
        self.calls = 0
        self.fail_t2 = False
        self.t4 = T4_OK

    def resolve_model_version(self) -> str:
        return VERSION

    def complete(self, req: ChatRequest) -> ChatResponse:
        if self.interrupt_at is not None and self.calls == self.interrupt_at:
            raise Interrupted
        schema = req.json_schema or {}
        is_t1 = "deficiencies" in schema.get("properties", {})
        is_t4 = "anyOf" in schema  # RemediationOutput exports a top-level anyOf
        if not is_t1 and self.fail_t2:
            raise ProviderError("down")
        self.calls += 1
        text = T1_OK if is_t1 else self.t4 if is_t4 else (self.t2.pop(0) if self.t2 else T2_OK)
        return ChatResponse(
            text=text,
            input_tokens=max(100, len(req.user) // 3),
            output_tokens=5,
            model_version=VERSION,
            latency_s=0.1,
            finish_reason="stop",
        )


def _cfg(**over: Any) -> ModelConfig:
    base: dict[str, Any] = {
        "name": "fake", "provider": "openai_compatible", "base_url": "http://localhost:1/v1",
        "model": "fake:1b", "params": {"temperature": 0.7, "seed": 100},
    }  # fmt: skip
    return ModelConfig(**{**base, **over})


def _matrix(**over: Any) -> RunMatrix:
    base: dict[str, Any] = {
        "name": "t", "split": "dev", "letters": "pilot", "tasks": ["T1", "T2"],
        "t23_inputs": ["model"], "conditions": ["closed_book"], "models": ["fake"], "trials": 2,
    }  # fmt: skip
    return RunMatrix.model_validate({**base, **over})


LETTERS = ["L1", "L2"]
TEXTS = {x: f"{LETTER_MARKER} {x}" for x in LETTERS}


def _go(
    m: RunMatrix, fake: Fake, store: RunStore, cfg: ModelConfig | None = None, **kw: Any
) -> Any:
    args: dict[str, Any] = {
        "provider_factory": lambda _a: nullcontext(fake), "cfgs": {"fake": cfg or _cfg()},
        "store": store, "texts": TEXTS, "contexts": {}, "chunk_store": None, "progress": None,
    }  # fmt: skip
    return execute_matrix(m, LETTERS, **{**args, **kw})


def test_full_run_then_interrupt_and_resume_make_exactly_the_remaining_calls(
    tmp_path: Path,
) -> None:
    m = _matrix()
    store = RunStore(tmp_path / "runs")
    with pytest.raises(Interrupted):
        _go(m, Fake(interrupt_at=4), store)
    assert len(list(store.cache.iter_records())) == 4  # the four T1 cells
    fake = Fake()
    result = _go(m, fake, store)
    # T1: 2 letters x 2 trials (cached); T2: 4 #d items x 2 trials = 8 new calls.
    assert fake.calls == 8
    assert result.summary.cached == 0
    assert result.summary.new == 8
    assert len(list(store.cache.iter_records())) == 12
    assert not result.plan.missing
    again = Fake()
    _go(m, again, store)
    assert again.calls == 0


def test_d_items_of_this_invocation_run_in_the_same_invocation(tmp_path: Path) -> None:
    fake = Fake()
    result = _go(_matrix(trials=1), fake, RunStore(tmp_path / "runs"))
    assert fake.calls == 2 + 4
    assert result.plan.pending_d == {"fake": []}


def test_cached_format_failure_is_not_retried_but_an_error_is(tmp_path: Path) -> None:
    m = _matrix(tasks=["T2"], letters="gold", dev_gold="x.jsonl", t23_inputs=["gold"], trials=1)
    golds = [_gold("L1", QUOTE)]
    bad = '{"primary_category": "nonsense"}'
    store = RunStore(tmp_path / "runs")
    first = Fake(t2=[bad, bad])
    _go(m, first, store, golds=golds)
    assert first.calls == 2  # primary and one repair
    second = Fake()
    _go(m, second, store, golds=golds)
    assert second.calls == 0  # format_failure is a completed run
    # an error is uncached, so it is retried on the next run
    store2 = RunStore(tmp_path / "runs2")
    down = Fake()
    down.fail_t2 = True
    res = _go(m, down, store2, golds=golds)
    assert res.summary.by_status["error"] == 1
    assert down.calls == 0
    up = Fake()
    _go(m, up, store2, golds=golds)
    assert up.calls == 1


def test_ledger_has_one_line_per_call_including_repairs(tmp_path: Path) -> None:
    m = _matrix(tasks=["T2"], letters="gold", dev_gold="x.jsonl", t23_inputs=["gold"], trials=1)
    store = RunStore(tmp_path / "runs")
    fake = Fake(t2=['{"primary_category": "nonsense"}'])
    _go(m, fake, store, golds=[_gold("L1", QUOTE)])
    entries = store.ledger.entries()
    assert fake.calls == 2
    assert sorted(e.call_kind for e in entries) == ["primary", "repair"]


def test_budget_stop_fires_before_the_next_item(tmp_path: Path) -> None:
    cfg = _cfg(price_in_per_mtok=100_000.0, price_out_per_mtok=0.0)  # $10 per fake call
    fake = Fake()
    result = _go(_matrix(trials=1), fake, RunStore(tmp_path / "runs"), cfg=cfg, budget=Budget(15.0))
    assert result.budget_stopped
    assert fake.calls == 2  # $10 < $15 then $20 >= $15
    assert result.notes


# --- contexts at run time ---------------------------------------------------------------------


def _rag_matrix() -> RunMatrix:
    return _matrix(
        tasks=["T2"], letters="gold", dev_gold="x.jsonl", t23_inputs=["gold"],
        conditions=["closed_book", "retrieval"], corpus="v1", trials=1,
    )  # fmt: skip


def _contexts(bundle: Any) -> LoadedContexts:
    from crl_bench.schemas import ContextsMeta

    meta = ContextsMeta(
        corpus_version=bundle.corpus_version, corpus_meta_sha256="a" * 64,
        chunk_manifest_sha256="a" * 64,
        docs_manifest_sha256="a" * 64, index_meta_sha256=None, index_view_version="index-2",
        retriever="bm25", retrieval_config_sha256=bundle.retrieval_config_sha256,
        retrieval_config_file_sha256="c" * 64, condition=Condition.RETRIEVAL, split="dev",
        inputs="g", model=None, items_source="dev-gold:x.jsonl", n_items=1,
        bundles_sha256="d" * 64,
    )  # fmt: skip
    return {("fake", Condition.RETRIEVAL): [(meta, [bundle])]}


def test_retrieval_cells_run_with_the_rag_prompt_and_a_tampered_bundle_refuses(
    tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any]
) -> None:
    cs, bundle = store_and_bundle
    golds = [_gold("L1", QUOTE)]
    fake = Fake()
    res = _go(
        _rag_matrix(), fake, RunStore(tmp_path / "ok"), golds=golds, chunk_store=cs,
        contexts=_contexts(bundle),
    )  # fmt: skip
    assert fake.calls == 2  # the closed-book cell and the retrieval cell
    assert not res.plan.missing
    tampered = bundle.model_copy(update={"input_sha256": "0" * 64})
    bad = Fake()
    with pytest.raises(ValueError, match="input_sha256"):
        _go(
            _rag_matrix(), bad, RunStore(tmp_path / "bad"), golds=golds, chunk_store=cs,
            contexts=_contexts(tampered),
        )  # fmt: skip
    assert bad.calls == 1  # only the closed-book cell ran; no retrieval call was made


def test_context_item_refuses_a_tampered_bundle_directly(
    store_and_bundle: tuple[ChunkStore, Any],
) -> None:
    cs, bundle = store_and_bundle
    assert context_item(bundle, QUOTE, cs).fields  # the genuine one is fine
    other = bundle.model_copy(update={"input_sha256": "f" * 64})
    with pytest.raises(ValueError, match="input_sha256"):
        context_item(other, QUOTE, cs)


# --- texts and the report ------------------------------------------------------------------------


def test_load_run_texts_equals_the_pilot_loader(tmp_path: Path) -> None:
    man, interim = _repo(tmp_path)
    ids = ["crl-syn-20200101"]
    assert load_run_texts(man, interim, "2026-10-05", ids) == load_letter_texts(
        interim, "2026-10-05", ids
    )
    with pytest.raises(ExecuteError, match="no canonical text"):
        load_run_texts(man, interim, "2026-10-05", ["nope"])


def _reports(m: RunMatrix, store: RunStore, plan: Any, out: Path, versions: dict[str, str]) -> str:
    (path,) = write_reports(
        m, "e" * 64, plan, versions, {"fake": _cfg()}, store, {}, reports_dir=out,
        runs_dir=out / "runs",
    )  # fmt: skip
    return path.read_text("utf-8")


def test_report_is_deterministic_text_free_and_offline_equals_online(tmp_path: Path) -> None:
    m = _matrix()
    store = RunStore(tmp_path / "runs")
    fake = Fake()
    result = _go(m, fake, store)
    online = _reports(m, store, result.plan, tmp_path / "a", result.versions)
    again = _reports(m, store, result.plan, tmp_path / "b", result.versions)
    calls = fake.calls
    offline_plan = plan_from_cache(m, LETTERS, store, result.versions, {}, cfgs={"fake": _cfg()})
    offline = _reports(m, store, offline_plan, tmp_path / "c", result.versions)
    assert online == again == offline
    assert fake.calls == calls  # offline makes no call
    for secret in (MARKER, LETTER_MARKER, QUOTE):
        assert secret not in online
    assert not re.search(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", online)  # no timestamps
    assert "DEV — not a headline result" in online
    assert "| T1 | closed_book | letters | 4 | 4 |" in online
    assert "latency p50" in online
    assert VERSION in online


def test_a_test_report_goes_to_the_ignored_runs_dir(tmp_path: Path) -> None:
    from crl_bench.runs.report import report_path

    m = RunMatrix.model_validate(
        {
            "name": "t", "split": "test", "letters": "sample", "gold": "v1", "tasks": ["T2"],
            "t23_inputs": ["gold"], "conditions": ["closed_book"], "models": ["fake"], "trials": 1,
        }
    )  # fmt: skip
    assert report_path(m, "fake", reports_dir=Path("reports"), runs_dir=Path("runs")) == Path(
        "runs/reports/run-t-fake.md"
    )


# --- fix round 1 -----------------------------------------------------------------------------


def test_interrupt_in_the_middle_of_a_t1_batch_then_resume(tmp_path: Path) -> None:
    m = _matrix()
    store = RunStore(tmp_path / "runs")
    with pytest.raises(Interrupted):
        _go(m, Fake(interrupt_at=1), store)
    assert len(list(store.cache.iter_records())) == 1
    fake = Fake()
    _go(m, fake, store)
    assert fake.calls == 11  # 12 cells in all, one already cached
    assert len(list(store.cache.iter_records())) == 12


def test_budget_of_zero_stops_before_the_first_item(tmp_path: Path) -> None:
    fake = Fake()
    result = _go(_matrix(trials=1), fake, RunStore(tmp_path / "runs"), budget=Budget(0.0))
    assert result.budget_stopped
    assert fake.calls == 0


def test_retrieval_trials_have_distinct_keys_with_the_index_view_in_the_params(
    tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    cs, bundle = store_and_bundle
    m = _matrix(
        tasks=["T2"], letters="gold", dev_gold="x.jsonl", t23_inputs=["gold"],
        conditions=["retrieval"], corpus="v1", trials=3,
    )  # fmt: skip
    store = RunStore(tmp_path / "runs")
    _go(m, Fake(), store, golds=[_gold("L1", QUOTE)], chunk_store=cs, contexts=_contexts(bundle))
    recs = list(store.cache.iter_records())
    assert len(recs) == 3
    assert len({r.cache_key for r in recs}) == 3
    for r in recs:
        assert r.key.params["index_view_version"] == INDEX_VIEW_VERSION
        assert r.key.params["corpus_version"] == "v1"
        assert "retrieval_config_sha256" in r.key.params
    item = context_item(bundle, QUOTE, cs)
    monkeypatch.setattr("crl_bench.runs.runner.INDEX_VIEW_VERSION", "index-3")
    other = context_item(bundle, QUOTE, cs)
    assert item.key_params["index_view_version"] != other.key_params["index_view_version"]
    with pytest.raises(ValueError, match="index view"):
        context_item(bundle, QUOTE, cs, index_view_version="index-2")  # meta says old view


def test_tampered_bundle_is_a_typed_error(
    tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any]
) -> None:
    cs, bundle = store_and_bundle
    tampered = bundle.model_copy(update={"input_sha256": "0" * 64})
    with pytest.raises(ExecuteError, match="input_sha256"):
        _go(
            _rag_matrix(), Fake(), RunStore(tmp_path / "r"), golds=[_gold("L1", QUOTE)],
            chunk_store=cs, contexts=_contexts(tampered),
        )  # fmt: skip


def test_refrozen_bundle_makes_cells_absent_and_the_report_excludes_old_records(
    tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any]
) -> None:
    from crl_bench.runs.matrix import dry_run_lines

    cs, bundle = store_and_bundle
    m = _rag_matrix()
    golds = [_gold("L1", QUOTE)]
    store = RunStore(tmp_path / "runs")
    result = _go(m, Fake(), store, golds=golds, chunk_store=cs, contexts=_contexts(bundle))
    assert not result.plan.missing
    # the same item re-frozen with another passage block: another input hash
    new = bundle.model_copy(update={"input_sha256": "1" * 64})
    plan = plan_from_cache(
        m, LETTERS, store, result.versions, _contexts(new), golds, cfgs={"fake": _cfg()}
    )
    stale_cells = [c for c in plan.missing if c.condition is Condition.RETRIEVAL]
    assert len(stale_cells) == 1
    assert not [c for c in plan.missing if c.condition is Condition.CLOSED_BOOK]
    lines = dry_run_lines(m, plan, {"fake": _cfg()}, result.versions)
    assert any("retrieval" in ln and "(absent 1, error 0)" in ln for ln in lines)
    text = _reports(m, store, plan, tmp_path / "out", result.versions)
    row = next(ln for ln in text.splitlines() if ln.startswith("| T2 | retrieval"))
    cols = [c.strip() for c in row.strip("|").split("|")]
    assert cols[4] == "0"  # ok: the old record is excluded
    assert cols[8] == "1"  # stale (excluded)


def test_an_attempted_cell_without_a_record_reports_an_error_bucket_not_absent(
    tmp_path: Path,
) -> None:
    from crl_bench.runs.report import error_bucket

    m = _matrix(tasks=["T2"], letters="gold", dev_gold="x.jsonl", t23_inputs=["gold"], trials=1)
    store = RunStore(tmp_path / "runs")
    cfg = _cfg(context_window=150)  # every answer overflows the window: an uncached error
    result = _go(m, Fake(), store, cfg=cfg, golds=[_gold("L1", QUOTE)])
    assert result.summary.by_status["error"] == 1
    assert error_bucket(result.summary.errors[0][2]) == "context overflow"
    text = _reports(m, store, result.plan, tmp_path / "out", result.versions)
    assert "error: attempted (1 call(s)), no completed record" in text
    assert QUOTE not in text


def test_budget_note_is_not_in_the_report(tmp_path: Path) -> None:
    cfg = _cfg(price_in_per_mtok=100_000.0, price_out_per_mtok=0.0)
    m = _matrix(trials=1)
    store = RunStore(tmp_path / "runs")
    result = _go(m, Fake(), store, cfg=cfg, budget=Budget(15.0))
    assert result.notes
    online = _reports(m, store, result.plan, tmp_path / "a", result.versions)
    again = _reports(
        m, store, plan_from_cache(m, LETTERS, store, result.versions, {}, cfgs={"fake": _cfg()}),
        tmp_path / "b", result.versions,
    )  # fmt: skip
    assert "budget" not in online
    assert online == again


def test_t1_cells_carry_the_letter_text_hash_and_a_changed_text_is_stale(
    tmp_path: Path,
) -> None:
    m = _matrix(tasks=["T1"], trials=1)
    store = RunStore(tmp_path / "runs")
    result = _go(m, Fake(), store)
    same = plan_from_cache(
        m, LETTERS, store, result.versions, {}, texts=TEXTS, cfgs={"fake": _cfg()}
    )
    assert not same.missing
    edited = {**TEXTS, "L1": "edited letter"}
    plan = plan_from_cache(
        m, LETTERS, store, result.versions, {}, texts=edited, cfgs={"fake": _cfg()}
    )
    assert [c.item_id for c in plan.missing] == ["L1"]
    plan_unchecked = plan_from_cache(m, LETTERS, store, result.versions, {}, cfgs={"fake": _cfg()})
    assert not plan_unchecked.missing  # no text: inputs unchecked


def test_attempts_do_not_count_calls_that_completed_under_another_version(tmp_path: Path) -> None:
    m = _matrix(tasks=["T2"], letters="gold", dev_gold="x.jsonl", t23_inputs=["gold"], trials=1)
    store = RunStore(tmp_path / "runs")
    result = _go(m, Fake(), store, golds=[_gold("L1", QUOTE)])
    assert not result.plan.missing  # one completed record, one ledger line
    other = {"fake": "other:1b@sha256:ffff"}
    plan = plan_from_cache(
        m, LETTERS, store, other, {}, [_gold("L1", QUOTE)], cfgs={"fake": _cfg()}
    )
    assert len(plan.missing) == 1
    text = _reports(m, store, plan, tmp_path / "out", other)
    assert "attempted" not in text
    assert "| absent |" in text


def test_a_d_bundle_made_under_another_t1_prompt_is_unusable(store_and_bundle: Any) -> None:
    from crl_bench.runs.contexts import d_items_source, usable_bundles
    from crl_bench.schemas import ContextsMeta

    _cs, bundle = store_and_bundle
    meta = ContextsMeta(
        corpus_version=bundle.corpus_version, corpus_meta_sha256="a" * 64,
        chunk_manifest_sha256="a" * 64, docs_manifest_sha256="a" * 64, index_meta_sha256=None,
        index_view_version="index-2", retriever="bm25",
        retrieval_config_sha256=bundle.retrieval_config_sha256,
        retrieval_config_file_sha256="c" * 64, condition=Condition.RETRIEVAL, split="dev",
        inputs="d", model="fake", items_source=d_items_source("fake", VERSION, "a" * 64),
        n_items=1, bundles_sha256="d" * 64,
    )  # fmt: skip
    loaded = {("fake", Condition.RETRIEVAL): [(meta, [bundle])]}
    versions = {"fake": VERSION}
    assert usable_bundles(loaded, versions, "a" * 64)[("fake", Condition.RETRIEVAL)]
    assert usable_bundles(loaded, versions, "b" * 64)[("fake", Condition.RETRIEVAL)] == {}


def _d_contexts(bundle: Any, t1_sha: str, built: list[str], skipped: dict[str, str]) -> Any:
    from crl_bench.runs.contexts import d_items_source
    from crl_bench.schemas import ContextsMeta

    meta = ContextsMeta(
        corpus_version=bundle.corpus_version, corpus_meta_sha256="a" * 64,
        chunk_manifest_sha256="a" * 64, docs_manifest_sha256="a" * 64, index_meta_sha256=None,
        index_view_version="index-2", retriever="bm25",
        retrieval_config_sha256=bundle.retrieval_config_sha256,
        retrieval_config_file_sha256="c" * 64, condition=Condition.RETRIEVAL, split="dev",
        inputs="d", model="fake", items_source=d_items_source("fake", VERSION, t1_sha),
        n_items=len(built), bundles_sha256="d" * 64, skipped=skipped,
    )  # fmt: skip
    bundles = [bundle.model_copy(update={"item_id": i}) for i in built]
    return {("fake", Condition.RETRIEVAL): [(meta, bundles)]}


def test_a_d_item_the_contexts_file_skipped_does_not_read_as_stale_bundles(
    tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any]
) -> None:
    from crl_bench.runs.contexts import EMPTY_QUERY

    cs, bundle = store_and_bundle
    m = _matrix(conditions=["closed_book", "retrieval"], corpus="v1", trials=1)
    store = RunStore(tmp_path / "runs")
    _go(m, Fake(), store)  # T1 trial 0 now names L1#d1, L1#d2, L2#d1, L2#d2
    t1_sha = load_prompt(m.prompts.T1).sha256
    built = ["L1#d1", "L1#d2", "L2#d1"]
    stale = _d_contexts(bundle, t1_sha, built, {})
    with pytest.raises(ExecuteError, match="do not match the current T1 trial-0 deficiencies"):
        _go(m, Fake(), store, chunk_store=cs, contexts=stale)
    ctx = _d_contexts(bundle, t1_sha, built, {"L2#d2": EMPTY_QUERY})
    result = _go(m, Fake(), store, chunk_store=cs, contexts=ctx)
    why = [s.reason for s in result.plan.skipped if s.item_id == "L2#d2"]
    assert why
    assert all(EMPTY_QUERY in r for r in why)


def test_a_bundle_built_from_another_quote_is_no_bundle_and_never_cached(
    tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any]
) -> None:
    cs, bundle = store_and_bundle
    m = _rag_matrix()
    store = RunStore(tmp_path / "runs")
    result = _go(
        m, Fake(), store, golds=[_gold("L1", QUOTE)], chunk_store=cs, contexts=_contexts(bundle)
    )
    assert not result.plan.missing
    edited = [_gold("L1", QUOTE + " (edited)")]  # the current quote is no longer the bundle's
    plan = plan_from_cache(
        m, LETTERS, store, result.versions, _contexts(bundle), edited, cfgs={"fake": _cfg()}
    )
    assert not [c for c in plan.cells if c.condition is Condition.RETRIEVAL]
    assert [s.reason for s in plan.skipped if s.condition is Condition.RETRIEVAL] == [
        "no bundle: quote changed since it was built: run `crl-bench retrieval contexts --matrix t`"
    ]


def test_a_test_split_report_must_be_git_ignored_and_nothing_is_written_otherwise(
    tmp_path: Path,
) -> None:
    from crl_bench.runs.report import UnignoredOutputError

    m = RunMatrix.model_validate(
        {
            "name": "t", "split": "test", "letters": "sample", "gold": "v1", "tasks": ["T1"],
            "t23_inputs": ["model"], "conditions": ["closed_book"], "models": ["fake"],
            "trials": 2,
        }
    )  # fmt: skip
    store = RunStore(tmp_path / "runs")
    plan = plan_from_cache(m, LETTERS, store, {"fake": VERSION}, {}, cfgs={"fake": _cfg()})
    args: dict[str, Any] = {
        "reports_dir": tmp_path / "reports", "runs_dir": tmp_path / "runs",
    }  # fmt: skip
    common: dict[str, Any] = {**args}
    with pytest.raises(UnignoredOutputError, match="not git-ignored"):
        write_reports(
            m,
            "e" * 64,
            plan,
            {"fake": VERSION},
            {"fake": _cfg()},
            store,
            {},
            **common,
            is_ignored=lambda _p: False,
        )
    assert not (tmp_path / "runs" / "reports").exists()
    (path,) = write_reports(
        m,
        "e" * 64,
        plan,
        {"fake": VERSION},
        {"fake": _cfg()},
        store,
        {},
        **common,
        is_ignored=lambda _p: True,
    )
    assert path.is_file()


# --- T4 ----------------------------------------------------------------------------------------


def _t4_matrix(**over: Any) -> RunMatrix:
    return _matrix(
        tasks=["T4"], letters="gold", dev_gold="x.jsonl", t23_inputs=["gold"],
        conditions=["closed_book", "retrieval"], corpus="v1", trials=3, **over,
    )  # fmt: skip


def _gold_with_requests(*requests: str) -> Any:
    from crl_bench.schemas import CharSpan, GoldFdaRequest

    g = _gold("L1", QUOTE)
    d = g.deficiencies[0]
    reqs = [GoldFdaRequest(span=CharSpan(start=0, end=len(r)), quote=r) for r in requests]
    return g.model_copy(update={"deficiencies": [d.model_copy(update={"fda_requests": reqs})]})


def test_t4_runs_three_distinct_trials_per_condition_with_the_t4_keys(
    tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any]
) -> None:
    cs, bundle = store_and_bundle
    store = RunStore(tmp_path / "runs")
    golds = [_gold_with_requests(QUOTE[:10])]
    fake = Fake()
    res = _go(
        _t4_matrix(), fake, store, golds=golds, chunk_store=cs, contexts=_contexts(bundle)
    )  # fmt: skip
    assert fake.calls == 6  # 1 gold item x 2 conditions x 3 trials
    assert not res.plan.missing
    recs = [r for r in store.cache.iter_records() if r.key.task is Task.T4_REMEDIATION]
    assert len({r.cache_key for r in recs}) == 6
    rag = [r for r in recs if r.key.condition is Condition.RETRIEVAL]
    assert len(rag) == 3
    for r in rag:
        assert r.key.params["context_input_sha256"] == bundle.input_sha256
        assert "requests_sha256" in r.key.params
    for r in recs:
        assert r.key.params["max_tokens"] == _cfg().params.max_tokens


def test_t4_t1_and_t2_keys_are_unchanged_by_the_t4_token_budget() -> None:
    from crl_bench.providers.config import load_models
    from crl_bench.runs.runner import build_key
    from crl_bench.schemas import ClassificationMappingOutput, ExtractionOutput

    root = Path(__file__).resolve().parents[2] / "configs" / "models.yaml"
    for alias, cfg in load_models(root).items():
        if "T4" not in cfg.task_max_tokens:
            continue
        assert cfg.task_max_tokens["T4"] == 2048, alias
        without = cfg.model_copy(
            update={"task_max_tokens": {k: v for k, v in cfg.task_max_tokens.items() if k != "T4"}}
        )
        for task, model, name in (
            (Task.T1_EXTRACTION, ExtractionOutput, "t1_extraction.v2"),
            (Task.T2_CLASSIFICATION, ClassificationMappingOutput, "t2t3_classify_map_closed.v1"),
        ):
            tpl = load_prompt(name)
            args = (task, Condition.CLOSED_BOOK, "i", {"f": "x"}, "v@sha256:a", 0, 1, model)
            assert build_key(cfg, tpl, *args) == build_key(without, tpl, *args)


def test_t4_rag_record_with_other_requests_is_stale_with_and_without_a_store(
    tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any]
) -> None:
    cs, bundle = store_and_bundle
    m = _t4_matrix()
    store = RunStore(tmp_path / "runs")
    first = [_gold_with_requests("Submit the report.")]
    result = _go(m, Fake(), store, golds=first, chunk_store=cs, contexts=_contexts(bundle))
    plan = plan_from_cache(
        m, LETTERS, store, result.versions, _contexts(bundle), first, cfgs={"fake": _cfg()}
    )
    assert not plan.missing  # without a store: matched through the params
    other = [_gold_with_requests("Submit another report.")]
    for chunk_store in (None, cs):
        stale = plan_from_cache(
            m,
            LETTERS,
            store,
            result.versions,
            _contexts(bundle),
            other,
            chunk_store=chunk_store,
            cfgs={"fake": _cfg()},
        )
        rag = {c for c in stale.missing if c.condition is Condition.RETRIEVAL}
        assert len(rag) == 3, chunk_store  # every trial of the retrieval cell
        # closed-book: the request list is part of its fields, so it is stale as well
        assert {c.condition for c in stale.missing} == {Condition.RETRIEVAL, Condition.CLOSED_BOOK}
    other_bundle = bundle.model_copy(update={"input_sha256": "9" * 64})
    changed = plan_from_cache(
        m, LETTERS, store, result.versions, _contexts(other_bundle), first, cfgs={"fake": _cfg()}
    )
    assert {c.condition for c in changed.missing} == {Condition.RETRIEVAL}


def test_t4_oracle_is_gold_only_and_d_cells_wait_for_t1(tmp_path: Path) -> None:
    m = _matrix(
        tasks=["T4"], letters="pilot", t23_inputs=["model"], conditions=["closed_book"], trials=1
    )
    store = RunStore(tmp_path / "runs")
    plan = plan_from_cache(m, LETTERS, store, {"fake": VERSION}, {}, cfgs={"fake": _cfg()})
    assert plan.cells == []
    assert plan.pending_d == {"fake": LETTERS}
    result = _go(_matrix(trials=1, tasks=["T1", "T4"]), Fake(), store)
    assert not result.plan.missing
    assert {c.task for c in result.plan.cells} == {Task.T1_EXTRACTION, Task.T4_REMEDIATION}
    assert len([c for c in result.plan.cells if c.task is Task.T4_REMEDIATION]) == 4  # 4 #d items


def test_t4_report_is_deterministic_text_free_and_offline_equals_online(
    tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any]
) -> None:
    cs, bundle = store_and_bundle
    m = _t4_matrix()
    store = RunStore(tmp_path / "runs")
    golds = [_gold_with_requests("Submit the report.")]
    result = _go(m, Fake(), store, golds=golds, chunk_store=cs, contexts=_contexts(bundle))
    online = _reports(m, store, result.plan, tmp_path / "a", result.versions)
    plan = plan_from_cache(
        m, LETTERS, store, result.versions, _contexts(bundle), golds, cfgs={"fake": _cfg()}
    )
    offline = _reports(m, store, plan, tmp_path / "b", result.versions)
    assert online == offline
    assert online == _reports(m, store, plan, tmp_path / "c", result.versions)
    for text in (QUOTE, T4_ACTION, "Submit the report."):
        assert text not in online
    assert not re.search(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d", online)  # no timestamps
    assert "prompt T4_closed sha256" in online
    assert "prompt T4_rag sha256" in online
    assert "T4 RAG inputs checked by bundle and request hash" in online
    assert "| T4 | retrieval | #g (gold) | 3 | 3 |" in online


def test_t2_only_reports_have_no_t4_lines(tmp_path: Path) -> None:
    m = _matrix(trials=1)
    store = RunStore(tmp_path / "runs")
    result = _go(m, Fake(), store)
    text = _reports(m, store, result.plan, tmp_path / "out", result.versions)
    assert "T4" not in text


def test_t4_records_go_stale_when_the_requests_rendering_changes_even_without_a_store(
    tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from crl_bench.runs import runner

    cs, bundle = store_and_bundle
    m = _t4_matrix()
    store = RunStore(tmp_path / "runs")
    golds = [_gold_with_requests("Submit the report.")]
    result = _go(m, Fake(), store, golds=golds, chunk_store=cs, contexts=_contexts(bundle))
    monkeypatch.setattr(runner, "requests_text", lambda r: " | ".join(r))
    plan = plan_from_cache(
        m, LETTERS, store, result.versions, _contexts(bundle), golds, cfgs={"fake": _cfg()}
    )
    assert {c.condition for c in plan.missing} == {Condition.CLOSED_BOOK, Condition.RETRIEVAL}
    assert len(plan.missing) == 6


def test_planner_cells_equal_the_executors_t4_items(tmp_path: Path) -> None:
    from crl_bench.runs.execute import _t4_inputs
    from crl_bench.runs.matrix import fields_sha256
    from crl_bench.runs.runner import remediation_item

    m = _matrix(trials=1, tasks=["T1", "T4"], t23_inputs=["gold", "model"], letters="gold",
                dev_gold="x.jsonl")  # fmt: skip
    store = RunStore(tmp_path / "runs")
    golds = [_gold_with_requests("Submit the report.")]
    result = _go(m, Fake(), store, golds=golds)
    inputs = _t4_inputs(
        m,
        "fake",
        VERSION,
        LETTERS,
        golds,
        store,
        load_prompt(m.prompts.T1).sha256,
        TEXTS,
        output_schemas({"fake": _cfg()}),
        {"fake": _cfg()},
    )
    cells = {c.item_id: c for c in result.plan.cells if c.task is Task.T4_REMEDIATION}
    assert set(cells) == set(inputs)
    assert any("#g" in i for i in inputs)
    assert any("#d" in i for i in inputs)
    for item_id, (quote, requests) in inputs.items():
        expected = fields_sha256(remediation_item(item_id, quote, requests).fields)
        assert cells[item_id].input_sha256 == expected
    assert not result.plan.missing  # the executor's records match the planner's cells


def test_a_t4_key_carries_the_t4_token_budget_from_the_real_models_yaml() -> None:
    from crl_bench.providers.config import load_models
    from crl_bench.runs.runner import build_key, effective_max_tokens, remediation_item
    from crl_bench.schemas import RemediationOutput

    root = Path(__file__).resolve().parents[2] / "configs" / "models.yaml"
    checked = 0
    for cfg in load_models(root).values():
        if "T4" not in cfg.task_max_tokens:
            continue
        item = remediation_item("L#g1", "q", ["r"])
        key = build_key(
            cfg, load_prompt("t4_remediation_closed.v1"), Task.T4_REMEDIATION,
            Condition.CLOSED_BOOK, item.item_id, item.fields, "v@sha256:a", 0, 1,
            RemediationOutput,
        )  # fmt: skip
        assert effective_max_tokens(cfg, Task.T4_REMEDIATION) == 2048
        assert key.params["max_tokens"] == 2048
        checked += 1
    assert checked >= 2


def test_a_t4_rag_bundle_without_an_input_hash_is_refused_but_t2_is_not(
    tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any]
) -> None:
    from crl_bench.runs.matrix import MatrixError

    _, bundle = store_and_bundle
    bare = bundle.model_copy(update={"input_sha256": None})
    store = RunStore(tmp_path / "runs")
    golds = [_gold_with_requests("Submit the report.")]
    with pytest.raises(MatrixError, match="no input_sha256"):
        plan_from_cache(
            _t4_matrix(),
            LETTERS,
            store,
            {"fake": VERSION},
            _contexts(bare),
            golds,
            cfgs={"fake": _cfg()},
        )
    plan = plan_from_cache(
        _rag_matrix(),
        LETTERS,
        store,
        {"fake": VERSION},
        _contexts(bare),
        golds,
        cfgs={"fake": _cfg()},
    )
    assert plan.cells


def test_t4_only_reports_print_only_the_t4_and_t1_prompt_shas(
    tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any]
) -> None:
    cs, bundle = store_and_bundle
    m = _t4_matrix()
    store = RunStore(tmp_path / "runs")
    result = _go(
        m, Fake(), store, golds=[_gold_with_requests("r")], chunk_store=cs,
        contexts=_contexts(bundle),
    )  # fmt: skip
    text = _reports(m, store, result.plan, tmp_path / "out", result.versions)
    assert "prompt T4_rag sha256" in text
    assert "prompt T2_" not in text


# --- review fixes: model params in the plan, skipped #d items, a budget stop on a matrix -------


@pytest.mark.parametrize(
    ("changed", "planned", "calls"),
    [
        ({"params": {"temperature": 0.5, "seed": 100}}, 2, 6),  # T1 stale: #d items not yet known
        ({"params": {"temperature": 0.7, "seed": 101}}, 2, 6),
        ({"params": {"temperature": 0.7, "seed": 100, "max_tokens": 777}}, 2, 6),
        ({"task_max_tokens": {"T1": 8192}}, 2, 2),  # same #d quotes: their T2 cells stay cached
        ({"task_max_tokens": {"T2": 2048}}, 4, 4),  # only the four T2 cells
    ],
)
def test_a_changed_model_param_makes_the_cells_missing_and_they_rerun(
    tmp_path: Path, changed: dict[str, Any], planned: int, calls: int
) -> None:
    m = _matrix(trials=1)
    store = RunStore(tmp_path / "runs")
    first = _go(m, Fake(), store)
    assert not first.plan.missing
    new_cfg = _cfg(**changed)
    stale = plan_from_cache(
        m, LETTERS, store, first.versions, {}, texts=TEXTS, cfgs={"fake": new_cfg}
    )
    assert len(stale.missing) == planned
    fake = Fake()
    second = _go(m, fake, store, cfg=new_cfg)
    assert fake.calls == calls
    assert not second.plan.missing
    text = _reports(m, store, second.plan, tmp_path / "out", second.versions)
    assert "stale" in text


def test_report_ignores_records_made_under_other_params(tmp_path: Path) -> None:
    m = _matrix(tasks=["T1"], trials=1)
    store = RunStore(tmp_path / "runs")
    _go(m, Fake(), store)
    new_cfg = _cfg(task_max_tokens={"T1": 8192})
    plan = plan_from_cache(
        m, LETTERS, store, {"fake": VERSION}, {}, texts=TEXTS, cfgs={"fake": new_cfg}
    )
    (path,) = write_reports(
        m, "e" * 64, plan, {"fake": VERSION}, {"fake": new_cfg}, store, {},
        reports_dir=tmp_path / "out", runs_dir=tmp_path / "out" / "runs",
    )  # fmt: skip
    row = next(ln for ln in path.read_text("utf-8").splitlines() if ln.startswith("| T1 |"))
    cols = [c.strip() for c in row.strip("|").split("|")]
    assert cols[4] == "0"
    assert cols[8] == "2"  # ok 0; both old records excluded as stale


class _RedactedT1(Fake):
    """T1 answers whose second quote is only redaction markers (no query)."""

    def complete(self, req: ChatRequest) -> ChatResponse:
        resp = super().complete(req)
        if "deficiencies" in (req.json_schema or {}).get("properties", {}):
            out = json.loads(T1_OK)
            out["deficiencies"][0]["quote"] = QUOTE  # retrievable
            out["deficiencies"][1]["quote"] = "(b) (4)\n(b) (6)"
            return resp.model_copy(update={"text": json.dumps(out)})
        return resp


def test_a_skipped_d_item_does_not_block_the_run(
    tmp_path: Path, store_and_bundle: tuple[ChunkStore, Any]
) -> None:
    from crl_bench.prompts import load_prompt
    from crl_bench.runs.contexts import d_items_source
    from crl_bench.runs.runner import model_items
    from crl_bench.schemas import ContextsMeta

    cs, _ = store_and_bundle
    m = _matrix(
        conditions=["closed_book", "retrieval"], corpus="v1", trials=1, t23_inputs=["model"]
    )
    store = RunStore(tmp_path / "runs")
    t1_only = _matrix(tasks=["T1"], trials=1)
    _go(t1_only, _RedactedT1(), store)
    t1_sha = load_prompt(m.prompts.T1).sha256
    from crl_bench.runs.matrix import t1_trial0_records

    recs = t1_trial0_records(store.cache, m, {"fake": VERSION}, t1_sha, TEXTS)["fake"]
    items, _, _ = model_items(LETTERS, recs)
    skipped: dict[str, str] = {}
    cfg = RetrievalConfig()
    bundles = build_bundles(
        items, Condition.RETRIEVAL, golds=[], cfg=cfg, store=cs,
        retriever=BM25Retriever(cs, cfg), corpus_version="v1",
        letter_meta={x: LetterMeta(on=date(2022, 6, 1), family_id=x) for x in LETTERS},
        skipped=skipped,
    )  # fmt: skip
    assert sorted(skipped) == ["L1#d2", "L2#d2"]
    assert len(bundles) == 2
    (meta,) = [
        ContextsMeta(
            corpus_version="v1", corpus_meta_sha256="a" * 64, chunk_manifest_sha256="a" * 64,
            docs_manifest_sha256="a" * 64, index_meta_sha256=None, index_view_version="index-2",
            retriever="bm25", retrieval_config_sha256=bundles[0].retrieval_config_sha256,
            retrieval_config_file_sha256="c" * 64, condition=Condition.RETRIEVAL, split="dev",
            inputs="d", model="fake", items_source=d_items_source("fake", VERSION, t1_sha),
            n_items=2, bundles_sha256="d" * 64, skipped=skipped,
        )
    ]  # fmt: skip
    fake = _RedactedT1()
    res = _go(
        m, fake, store, chunk_store=cs, contexts={("fake", Condition.RETRIEVAL): [(meta, bundles)]}
    )
    skips = [s for s in res.plan.skipped if s.condition is Condition.RETRIEVAL]
    assert sorted(s.item_id for s in skips) == ["L1#d2", "L2#d2"]
    assert fake.calls == 4 + 2  # four closed-book #d cells, two retrieval cells (T1 cached)


def test_a_budget_stop_on_a_two_model_matrix_still_writes_reports(tmp_path: Path) -> None:
    cfg = _cfg(price_in_per_mtok=100_000.0, price_out_per_mtok=0.0)  # $10 per fake call
    cfg2 = cfg.model_copy(update={"name": "fake2"})
    m = _matrix(trials=1, models=["fake", "fake2"])
    store = RunStore(tmp_path / "runs")
    fake = Fake()
    res = _go(
        m, fake, store, cfgs={"fake": cfg, "fake2": cfg2}, budget=Budget(15.0),
    )  # fmt: skip
    assert res.budget_stopped
    assert set(res.versions) == {"fake", "fake2"}
    paths = write_reports(
        m, "e" * 64, res.plan, res.versions, {"fake": cfg, "fake2": cfg2}, store, {},
        reports_dir=tmp_path / "out", runs_dir=tmp_path / "out" / "runs",
    )  # fmt: skip
    assert len(paths) == 2
    assert "unknown" in paths[1].read_text("utf-8").lower()
