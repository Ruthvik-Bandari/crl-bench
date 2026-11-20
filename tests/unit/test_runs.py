from __future__ import annotations

import json
import multiprocessing
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import pytest

from crl_bench.hashing import cache_key
from crl_bench.providers.config import ModelConfig
from crl_bench.runs.cache import CacheError, ResponseCache, sweep_stale_tmp
from crl_bench.runs.ledger import (
    Ledger,
    LedgerEntry,
    LedgerError,
    compute_cost,
    make_call_entry,
    summarize_ledger,
)
from crl_bench.runs.store import RunStore
from crl_bench.schemas import Condition, RunKey, RunRecord, Task

T0 = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)


def make_entry(
    rec: RunRecord,
    cfg: ModelConfig,
    *,
    call_kind: Literal["primary", "repair"] = "primary",
    input_tokens: int | None = None,
    output_tokens: int | None = None,
) -> LedgerEntry:
    """Ledger entry describing a whole record (test helper over ``make_call_entry``)."""
    return make_call_entry(
        rec.key,
        cfg,
        call_kind=call_kind,
        attempt_id="",
        input_tokens=rec.input_tokens if input_tokens is None else input_tokens,
        output_tokens=rec.output_tokens if output_tokens is None else output_tokens,
        latency_s=(rec.finished_at - rec.started_at).total_seconds(),
    )


def _key(trial: int = 0, *, model: str = "m1", task: Task = Task.T1_EXTRACTION) -> RunKey:
    return RunKey(
        task=task,
        condition=Condition.CLOSED_BOOK,
        item_id="letter-1",
        model=model,
        model_version="m1@abc",
        prompt_sha256="a" * 64,
        input_sha256="b" * 64,
        output_schema_sha256="e" * 64,
        params={"temperature": 0.0},
        trial_id=trial,
    )


def _rec(key: RunKey | None = None, **over: object) -> RunRecord:
    key = key or _key()
    fields: dict[str, object] = {
        "key": key,
        "cache_key": cache_key(key),
        "status": "ok",
        "raw_response": '{"x": 1}',
        "input_tokens": 1000,
        "output_tokens": 500,
        "started_at": T0,
        "finished_at": T0 + timedelta(seconds=2),
    }
    return RunRecord(**{**fields, **over})  # type: ignore[arg-type]


def _cfg(**over: object) -> ModelConfig:
    base: dict[str, object] = {
        "name": "m1",
        "provider": "openai_compatible",
        "base_url": "http://x.invalid/v1",
        "model": "m1",
    }
    return ModelConfig(**{**base, **over})  # type: ignore[arg-type]


def test_round_trip(tmp_path: Path) -> None:
    c = ResponseCache(tmp_path)
    assert c.get(_key()) is None
    rec = _rec()
    assert c.put(rec) is True
    assert c.get(_key()) == rec
    k = cache_key(_key())
    assert (tmp_path / k[:2] / f"{k}.json").is_file()


def test_distinct_trial_ids_distinct_files(tmp_path: Path) -> None:
    c = ResponseCache(tmp_path)
    for t in range(3):
        assert c.put(_rec(_key(t))) is True  # identical raw_response on purpose
    assert len(list(tmp_path.glob("*/*.json"))) == 3


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("task", Task.T2_CLASSIFICATION),
        ("condition", Condition.ORACLE),
        ("item_id", "letter-2"),
        ("model", "m2"),
        ("model_version", "m1@def"),
        ("prompt_sha256", "c" * 64),
        ("input_sha256", "d" * 64),
        ("output_schema_sha256", "f" * 64),
        ("params", {"temperature": 0.7}),
        ("trial_id", 1),
    ],
)
def test_changing_any_key_field_changes_path(tmp_path: Path, field: str, value: object) -> None:
    c = ResponseCache(tmp_path)
    changed = _key().model_copy(update={field: value})
    assert c.path_for(changed) != c.path_for(_key())


def test_identical_put_is_noop_and_different_refused(tmp_path: Path) -> None:
    c = ResponseCache(tmp_path)
    rec = _rec()
    c.put(rec)
    path = c.path_for(rec.key)
    before = path.read_bytes()
    assert c.put(rec) is False
    with pytest.raises(CacheError, match="overwrite"):
        c.put(_rec(raw_response="different"))
    assert path.read_bytes() == before


def test_put_rejects_inconsistent_cache_key(tmp_path: Path) -> None:
    with pytest.raises(CacheError):
        ResponseCache(tmp_path).put(_rec(cache_key="c" * 64))


def test_tamper_and_corruption_detected_never_deleted(tmp_path: Path) -> None:
    c = ResponseCache(tmp_path)
    c.put(_rec())
    path = c.path_for(_key())
    data = json.loads(path.read_text())
    data["cache_key"] = "d" * 64
    path.write_text(json.dumps(data))
    with pytest.raises(CacheError, match="cache_key"):
        c.get(_key())
    assert path.exists()
    # record whose key was swapped (valid pair, wrong file)
    other = _rec(_key(1))
    path.write_text(other.model_dump_json())
    with pytest.raises(CacheError):
        c.get(_key())
    path.write_text("{not json")
    with pytest.raises(CacheError, match="corrupt"):
        c.get(_key())
    assert path.read_text() == "{not json"


def _ledger_lines(directory: Path) -> list[str]:
    return [
        ln for f in sorted(directory.glob("ledger-*.jsonl")) for ln in f.read_text().splitlines()
    ]


def test_compute_cost_and_missing_prices() -> None:
    cfg = _cfg(price_in_per_mtok=3.0, price_out_per_mtok=15.0)
    assert compute_cost(cfg, 1_000_000, 500_000) == pytest.approx(10.5)
    assert compute_cost(_cfg(), 1_000_000, 1_000_000) == 0.0
    assert compute_cost(_cfg(price_in_per_mtok=2.0), 1_000_000, 1_000_000) == pytest.approx(2.0)


def test_make_entry_tokens_missing() -> None:
    e = make_entry(_rec(input_tokens=None, output_tokens=7), _cfg(price_out_per_mtok=1.0))
    assert (e.input_tokens, e.output_tokens, e.tokens_missing) == (0, 7, True)
    ok = make_entry(_rec(), _cfg())
    assert ok.tokens_missing is False
    assert ok.latency_s == 2.0
    assert ok.cost_usd == 0.0
    assert "raw_response" not in ok.model_dump()


def test_ledger_append_is_o_append_single_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flags: list[int] = []
    synced: list[int] = []
    real_open, real_fsync = os.open, os.fsync

    def spy_open(path: object, flag: int, *a: int) -> int:
        flags.append(flag)
        return real_open(path, flag, *a)  # type: ignore[arg-type]

    def spy_fsync(fd: int) -> None:
        synced.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(os, "open", spy_open)
    monkeypatch.setattr(os, "fsync", spy_fsync)
    Ledger(tmp_path / "l").append(make_entry(_rec(), _cfg()))
    assert flags[0] & os.O_APPEND
    assert len(synced) == 1


def test_summarize_totals(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    paid = _cfg(name="big", price_in_per_mtok=1000.0, price_out_per_mtok=2000.0)
    local = _cfg()
    store.ledger.append(make_entry(_rec(_key(0, model="big")), paid))
    store.ledger.append(make_entry(_rec(_key(1, model="big")), paid))
    store.ledger.append(make_entry(_rec(_key(0, model="m1", task=Task.T2_CLASSIFICATION)), local))
    s = summarize_ledger(tmp_path / "ledger")
    assert s.by_model["big"].calls == 2
    assert s.by_model["big"].cost_usd == pytest.approx(2 * (1.0 + 1.0))
    assert s.by_model["m1"].cost_usd == 0.0
    assert s.by_task["T1"].calls == 2
    assert s.by_task["T2"].calls == 1
    assert s.total.calls == 3
    assert s.total.input_tokens == 3000
    assert s.total.latency_s == pytest.approx(6.0)


def test_summarize_missing_ledger_is_empty(tmp_path: Path) -> None:
    s = summarize_ledger(tmp_path / "nope")
    assert s.total.calls == 0
    assert s.by_model == {}


def test_summarize_rejects_corrupt_line(tmp_path: Path) -> None:
    (tmp_path / "ledger-h-1.jsonl").write_text("garbage\n")
    with pytest.raises(LedgerError, match=r"ledger-h-1\.jsonl:1"):
        summarize_ledger(tmp_path)


def test_ledger_merges_files_and_dedupes_first_wins(tmp_path: Path) -> None:
    e = make_entry(_rec(), _cfg())
    dup = e.model_copy(update={"recorded_at": e.recorded_at + timedelta(seconds=5)})
    other = make_entry(_rec(_key(1)), _cfg())
    (tmp_path / "ledger-a-1.jsonl").write_text(e.model_dump_json() + "\n")
    (tmp_path / "ledger-b-2.jsonl").write_text(
        dup.model_dump_json() + "\n" + other.model_dump_json() + "\n"
    )
    got = Ledger(tmp_path).entries()
    assert [x.cache_key for x in got] == [e.cache_key, other.cache_key]
    assert got[0].recorded_at == e.recorded_at


def _race_worker(args: tuple[str, str, object]) -> str:
    root, variant, barrier = args
    c = ResponseCache(Path(root))
    rec = _rec(raw_response=variant)
    barrier.wait()  # type: ignore[attr-defined]
    try:
        return "new" if c.put(rec) else "noop"
    except CacheError:
        return "err"


@pytest.mark.parametrize("different", [False, True])
def test_concurrent_put_exactly_one_winner(tmp_path: Path, different: bool) -> None:
    ctx = multiprocessing.get_context("fork")
    with ctx.Manager() as mgr, ctx.Pool(8) as pool:
        for rnd in range(20):
            root = tmp_path / f"r{rnd}"
            barrier = mgr.Barrier(8)
            variants = [f"v{i % 2}" if different else "A" for i in range(8)]
            out = pool.map(_race_worker, [(str(root), v, barrier) for v in variants])
            assert out.count("new") == 1
            files = list(root.glob("*/*.json"))
            assert len(files) == 1
            winner = variants[out.index("new")]
            assert files[0].read_bytes() == _rec(raw_response=winner).model_dump_json().encode()
            if different:
                assert out.count("err") == sum(v != winner for v in variants)
            else:
                assert out.count("noop") == 7
            # ledgering only on a True put: one call per key
            store = RunStore(root)
            for o in out:
                if o == "new":
                    store.ledger.append(make_entry(_rec(raw_response=winner), _cfg()))
            assert summarize_ledger(root / "ledger").total.calls == 1


def test_ledger_conflicting_duplicate_raises(tmp_path: Path) -> None:
    e = make_entry(_rec(), _cfg())
    bad = e.model_copy(update={"cost_usd": 99.0})
    (tmp_path / "ledger-a-1.jsonl").write_text(e.model_dump_json() + "\n")
    (tmp_path / "ledger-b-2.jsonl").write_text(bad.model_dump_json() + "\n")
    with pytest.raises(LedgerError, match="conflicting duplicate"):
        Ledger(tmp_path).entries()


def test_ledger_primary_and_repair_are_distinct_entries(tmp_path: Path) -> None:
    rec = _rec()
    primary = make_entry(rec, _cfg())
    repair = make_entry(rec, _cfg(), call_kind="repair", input_tokens=5, output_tokens=6)
    led = Ledger(tmp_path)
    led.append(primary)
    led.append(repair)
    assert primary.call_kind == "primary"
    assert [e.call_kind for e in led.entries()] == ["primary", "repair"]
    assert summarize_ledger(tmp_path).total.calls == 2


def test_sweep_stale_tmp(tmp_path: Path) -> None:
    sub = tmp_path / "ab"
    sub.mkdir()
    old, new, entry = sub / ".x.old.tmp", sub / ".x.new.tmp", sub / "abc.json"
    for f in (old, new, entry):
        f.write_text("x")
    past = time.time() - 3 * 86400
    os.utime(old, (past, past))
    os.utime(entry, (past, past))
    assert sweep_stale_tmp(tmp_path) == 1
    assert not old.exists()
    assert new.exists()
    assert entry.exists()  # real entries are never touched
    assert sweep_stale_tmp(tmp_path / "missing") == 0
