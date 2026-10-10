from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import pytest

from crl_bench.hashing import canonical_json, sha256_text
from crl_bench.prompts import load_prompt
from crl_bench.providers.base import ChatRequest, ChatResponse, ProviderError
from crl_bench.providers.config import ModelConfig
from crl_bench.runs.ledger import Ledger
from crl_bench.runs.runner import (
    REPAIR_INSTRUCTION,
    SCHEMA_HEADING,
    BatchItem,
    run_batch,
    run_item,
)
from crl_bench.runs.store import RunStore
from crl_bench.schemas import ClassificationMappingOutput, Condition, Task

GOOD = json.dumps(
    {
        "primary_category": "product_quality",
        "secondary_category": None,
        "confidence": 0.7,
        "references": [],
        "abstain_reason": None,
    }
)
BAD = '{"primary_category": "nonsense"}'
FIELDS = {"deficiency_text": "Synthetic: the stability data are insufficient."}
VERSION = "fake:1b@sha256:abc123abc123"


class FakeProvider:
    """Scripted provider: each reply is text or an exception to raise."""

    def __init__(self, replies: list[str | Exception], *, version: str | Exception = VERSION):
        self.replies = list(replies)
        self.version = version
        self.requests: list[ChatRequest] = []

    def resolve_model_version(self) -> str:
        if isinstance(self.version, Exception):
            raise self.version
        return self.version

    def complete(self, req: ChatRequest) -> ChatResponse:
        self.requests.append(req)
        reply = self.replies.pop(0) if self.replies else GOOD
        if isinstance(reply, Exception):
            raise reply
        return ChatResponse(
            text=reply,
            input_tokens=10,
            output_tokens=5,
            model_version=VERSION,
            latency_s=0.1,
            finish_reason="stop",
        )


def _cfg(**over: object) -> ModelConfig:
    base: dict[str, object] = {
        "name": "fake",
        "provider": "openai_compatible",
        "base_url": "http://x.invalid/v1",
        "model": "fake:1b",
    }
    return ModelConfig(**{**base, **over})  # type: ignore[arg-type]


TEMPLATE = load_prompt("t2t3_classify_map_closed.v1")


def _run(provider: FakeProvider, store: RunStore, trial: int = 0, cfg: ModelConfig | None = None):  # type: ignore[no-untyped-def]
    return run_item(
        provider,
        cfg or _cfg(),
        TEMPLATE,
        Task.T2_CLASSIFICATION,
        Condition.CLOSED_BOOK,
        "d1",
        FIELDS,
        ClassificationMappingOutput,
        trial,
        store,
    )


def test_valid_first_answer_is_ok(tmp_path: Path) -> None:
    store, p = RunStore(tmp_path), FakeProvider([GOOD])
    rec = _run(p, store)
    assert (rec.status, rec.repaired, rec.raw_response) == ("ok", False, GOOD)
    assert len(p.requests) == 1
    assert rec.key.model_version == VERSION
    assert rec.key.prompt_sha256 == TEMPLATE.sha256
    assert rec.key.input_sha256 == sha256_text(canonical_json(FIELDS))
    assert rec.key.params["trial_id"] == 0
    assert rec.key.params["temperature"] == 0.0
    assert rec.input_tokens == 10
    assert store.get(rec.key) == rec


def test_invalid_then_valid_is_repaired_ok(tmp_path: Path) -> None:
    store, p = RunStore(tmp_path), FakeProvider([BAD, GOOD])
    rec = _run(p, store)
    assert (rec.status, rec.repaired, rec.raw_response) == ("ok", True, GOOD)
    assert (rec.input_tokens, rec.output_tokens) == (20, 10)
    repair = p.requests[1]
    assert FIELDS["deficiency_text"] in repair.user  # original message
    assert BAD in repair.user  # the invalid output
    assert "primary_category" in repair.user  # the validation error names the field
    assert repair.user.rstrip().endswith(REPAIR_INSTRUCTION)
    assert repair.system == p.requests[0].system


def test_invalid_twice_is_format_failure_with_one_repair(tmp_path: Path) -> None:
    store, p = RunStore(tmp_path), FakeProvider([BAD, "not json"])
    rec = _run(p, store)
    assert (rec.status, rec.repaired, rec.raw_response) == ("format_failure", False, "not json")
    assert len(p.requests) == 2  # exactly one repair
    assert store.get(rec.key) == rec  # cached: format failures are results


def test_ledger_records_both_calls(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    rec = _run(FakeProvider([BAD, GOOD]), store)
    entries = Ledger(tmp_path / "ledger").entries()
    assert [(e.cache_key, e.call_kind) for e in entries] == [
        (rec.cache_key, "primary"),
        (rec.cache_key, "repair"),
    ]
    assert all(e.input_tokens == 10 and e.output_tokens == 5 for e in entries)


def test_provider_error_is_error_and_batch_continues(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    p = FakeProvider([GOOD, ProviderError("boom"), GOOD])
    items = [BatchItem(f"d{i}", {"deficiency_text": f"synthetic {i}"}) for i in range(3)]
    lines: list[str] = []
    s = run_batch(
        p,
        _cfg(),
        TEMPLATE,
        Task.T2_CLASSIFICATION,
        Condition.CLOSED_BOOK,
        items,
        ClassificationMappingOutput,
        1,
        store,
        progress=lines.append,
    )
    assert dict(s.by_status) == {"ok": 2, "error": 1}
    assert (s.total, s.new, s.cached, s.provider_calls) == (3, 3, 0, 3)
    assert len(lines) == 3
    assert "error" in lines[1]
    # the error was not cached, so a rerun retries only it
    p2 = FakeProvider([GOOD])
    s2 = run_batch(
        p2,
        _cfg(),
        TEMPLATE,
        Task.T2_CLASSIFICATION,
        Condition.CLOSED_BOOK,
        items,
        ClassificationMappingOutput,
        1,
        store,
        progress=None,
    )
    assert (s2.cached, s2.new, len(p2.requests), dict(s2.by_status)) == (2, 1, 1, {"ok": 3})


def test_repair_provider_error_is_error(tmp_path: Path) -> None:
    rec = _run(FakeProvider([BAD, ProviderError("boom")]), RunStore(tmp_path))
    assert (rec.status, rec.raw_response) == ("error", BAD)


def test_rerun_makes_zero_provider_calls(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    items = [BatchItem("d1", FIELDS), BatchItem("d2", {"deficiency_text": "other"})]
    args = (_cfg(), TEMPLATE, Task.T2_CLASSIFICATION, Condition.CLOSED_BOOK, items)
    first = FakeProvider([GOOD, BAD, GOOD])
    s1 = run_batch(first, *args, ClassificationMappingOutput, 1, store, progress=None)
    assert (s1.new, s1.repaired, s1.provider_calls) == (2, 1, 3)
    second = FakeProvider([])
    s2 = run_batch(second, *args, ClassificationMappingOutput, 1, store, progress=None)
    assert second.requests == []
    assert (s2.cached, s2.new, s2.provider_calls, s2.repaired) == (2, 0, 0, 1)
    assert len(Ledger(tmp_path / "ledger").entries()) == 3  # cache hits add nothing


def test_trials_are_three_distinct_entries_with_identical_answers(tmp_path: Path) -> None:
    store, p = RunStore(tmp_path), FakeProvider([GOOD, GOOD, GOOD])
    s = run_batch(
        p,
        _cfg(),
        TEMPLATE,
        Task.T2_CLASSIFICATION,
        Condition.CLOSED_BOOK,
        [BatchItem("d1", FIELDS)],
        ClassificationMappingOutput,
        3,
        store,
        progress=None,
    )
    assert s.new == 3
    assert len(p.requests) == 3
    assert len(list((tmp_path / "cache").glob("*/*.json"))) == 3
    assert len({e.cache_key for e in Ledger(tmp_path / "ledger").entries()}) == 3


def test_unpinnable_model_is_error_and_makes_no_call(tmp_path: Path) -> None:
    p = FakeProvider([GOOD], version=ProviderError("no digest"))
    rec = _run(p, RunStore(tmp_path))
    assert rec.status == "error"
    assert p.requests == []
    assert not list((tmp_path / "cache").glob("*/*.json"))


def test_key_uses_pinned_version_not_response_version(tmp_path: Path) -> None:
    rec = _run(FakeProvider([GOOD], version="fake:1b@sha256:pinned000000"), RunStore(tmp_path))
    assert rec.key.model_version == "fake:1b@sha256:pinned000000"


def test_json_object_mode_appends_schema_to_system(tmp_path: Path) -> None:
    p = FakeProvider([GOOD])
    _run(p, RunStore(tmp_path), cfg=_cfg(supports_json_schema=False))
    system = p.requests[0].system
    assert system.startswith(TEMPLATE.system)
    assert SCHEMA_HEADING in system
    compact = canonical_json(ClassificationMappingOutput.model_json_schema())
    assert system.endswith(compact)
    assert "primary_category" in system
    assert p.requests[0].json_schema == ClassificationMappingOutput.model_json_schema()


def test_json_schema_mode_leaves_system_untouched(tmp_path: Path) -> None:
    p = FakeProvider([GOOD])
    _run(p, RunStore(tmp_path), cfg=_cfg(supports_json_schema=True))
    assert p.requests[0].system == TEMPLATE.system


def test_cache_conflict_is_error_not_overwrite(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = RunStore(tmp_path)
    good = _run(FakeProvider([GOOD]), store)
    path = store.cache.path_for(good.key)
    # Simulate a concurrent writer that stored a different record for this key after our get().
    other = good.model_copy(update={"raw_response": GOOD.replace("0.7", "0.6")})
    real_get = store.cache.get
    calls = {"n": 0}

    def get_once_missing(key):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        return None if calls["n"] == 1 else real_get(key)

    store.cache.get = get_once_missing  # type: ignore[method-assign]
    before = path.read_bytes()
    p = FakeProvider([other.raw_response or ""])
    with caplog.at_level(logging.WARNING):
        rec = _run(p, store)
    assert rec.status == "error"
    assert path.read_bytes() == before  # never overwritten
    assert str(path) in caplog.text


def test_cache_conflict_does_not_abort_batch(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    items = [BatchItem("d1", FIELDS), BatchItem("d2", {"deficiency_text": "y"})]
    seed = _run(FakeProvider([GOOD]), store)
    other = GOOD.replace("0.7", "0.6")
    real_get = store.cache.get
    first = {"done": False}

    def get_missing_first(key):  # type: ignore[no-untyped-def]
        if not first["done"]:
            first["done"] = True
            return None
        return real_get(key)

    store.cache.get = get_missing_first  # type: ignore[method-assign]
    s = run_batch(
        FakeProvider([other, GOOD]),
        _cfg(),
        TEMPLATE,
        Task.T2_CLASSIFICATION,
        Condition.CLOSED_BOOK,
        items,
        ClassificationMappingOutput,
        1,
        store,
        progress=None,
    )
    assert seed.status == "ok"
    assert dict(s.by_status) == {"error": 1, "ok": 1}


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("CRL_BENCH_LIVE") != "1", reason="set CRL_BENCH_LIVE=1")
def test_live_ollama_t2t3_item(tmp_path: Path) -> None:
    from crl_bench.providers.config import load_models
    from crl_bench.providers.openai_compatible import OpenAICompatibleProvider

    cfg = load_models(Path(__file__).resolve().parents[2] / "configs" / "models.yaml")[
        "ollama-qwen2.5-14b"
    ]
    store = RunStore(tmp_path)
    fields = {
        "deficiency_text": (
            "SYNTHETIC: The stability data submitted do not support the proposed 24-month "
            "shelf life; provide 12-month data from three commercial-scale batches."
        )
    }
    with OpenAICompatibleProvider(cfg) as provider:
        rec = run_item(
            provider,
            cfg,
            TEMPLATE,
            Task.T2_CLASSIFICATION,
            Condition.CLOSED_BOOK,
            "live-1",
            fields,
            ClassificationMappingOutput,
            0,
            store,
        )
        calls = {"n": 0}
        real = provider.complete

        def counting(req: ChatRequest) -> ChatResponse:
            calls["n"] += 1
            return real(req)

        provider.complete = counting  # type: ignore[method-assign]
        again = run_item(
            provider,
            cfg,
            TEMPLATE,
            Task.T2_CLASSIFICATION,
            Condition.CLOSED_BOOK,
            "live-1",
            fields,
            ClassificationMappingOutput,
            0,
            store,
        )
    print("status:", rec.status, "repaired:", rec.repaired)
    print("model_version:", rec.key.model_version)
    print("raw_response:", rec.raw_response)
    print("rerun provider calls:", calls["n"], "same record:", again == rec)
    assert rec.status in {"ok", "format_failure"}
    assert rec.key.model_version == "qwen2.5:14b@sha256:7cdf5a0187d5"
    assert calls["n"] == 0
    assert again == rec
