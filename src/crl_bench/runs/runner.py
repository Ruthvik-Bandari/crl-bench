"""Task runner: one cached, validated, at-most-one-repair model call per (item, trial).

Statuses: ``ok`` (valid, possibly after the repair), ``format_failure`` (invalid twice; scored
wrong), ``error`` (provider failure, unpinnable model, or cache conflict). Only ``ok`` and
``format_failure`` records are cached; an ``error`` is transient (or a bug) and is returned
without being stored, so a resumed run retries it.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Final, Literal

from pydantic import BaseModel, ValidationError

from crl_bench.hashing import cache_key, canonical_json, sha256_text
from crl_bench.prompts import PromptTemplate, render
from crl_bench.providers.base import ChatRequest, ChatResponse, Provider, ProviderError
from crl_bench.providers.config import ModelConfig
from crl_bench.runs.cache import CacheError
from crl_bench.runs.ledger import LedgerEntry, compute_cost, make_entry
from crl_bench.runs.store import RunStore
from crl_bench.schemas import Condition, RunKey, RunRecord, Task

log = logging.getLogger(__name__)

SCHEMA_HEADING: Final = "JSON schema the output must match (field names and types are exact):"
REPAIR_INSTRUCTION: Final = "Return only corrected JSON matching the schema."
_MAX_ERROR_CHARS = 2000

CallKind = Literal["primary", "repair"]


@dataclass(frozen=True)
class BatchItem:
    item_id: str
    fields: Mapping[str, str]


@dataclass(frozen=True)
class ItemOutcome:
    record: RunRecord
    cached: bool  # served from the cache, no provider call
    provider_calls: int


@dataclass
class BatchSummary:
    total: int = 0
    by_status: Counter[str] = field(default_factory=Counter)
    repaired: int = 0
    new: int = 0
    cached: int = 0
    provider_calls: int = 0


def _system_for(cfg: ModelConfig, template: PromptTemplate, output_model: type[BaseModel]) -> str:
    """json_object mode carries no schema, so show the model the field names in the prompt."""
    if cfg.supports_json_schema:
        return template.system
    schema = canonical_json(output_model.model_json_schema())
    return f"{template.system}\n\n{SCHEMA_HEADING}\n{schema}"


def _validation_text(exc: ValidationError) -> str:
    lines = [
        f"{'.'.join(map(str, e['loc'])) or '<root>'}: {e['msg']}"
        for e in exc.errors(include_url=False, include_input=False)
    ]
    return "\n".join(lines)[:_MAX_ERROR_CHARS]


def _repair_user(user: str, invalid: str, error: str) -> str:
    return (
        f"{user}\n\n"
        f"Your previous output was:\n{invalid}\n\n"
        f"It failed validation with this error:\n{error}\n\n"
        f"{REPAIR_INSTRUCTION}"
    )


def _validate(output_model: type[BaseModel], text: str) -> str | None:
    """None if valid, else the validation error text."""
    try:
        output_model.model_validate_json(text)
    except ValidationError as exc:
        return _validation_text(exc)
    return None


def build_key(
    cfg: ModelConfig,
    template: PromptTemplate,
    task: Task,
    condition: Condition,
    item_id: str,
    fields: Mapping[str, str],
    model_version: str,
    trial_id: int,
) -> RunKey:
    params: dict[str, float | int | str | bool | None] = {
        **cfg.params.model_dump(),
        "trial_id": trial_id,
    }
    return RunKey(
        task=task,
        condition=condition,
        item_id=item_id,
        model=cfg.name,
        model_version=model_version,
        prompt_sha256=template.sha256,
        input_sha256=sha256_text(canonical_json(dict(fields))),
        params=params,
        trial_id=trial_id,
    )


def _error_record(key: RunKey, started: datetime, raw: str | None = None) -> RunRecord:
    return RunRecord(
        key=key,
        cache_key=cache_key(key),
        status="error",
        raw_response=raw,
        started_at=started,
        finished_at=datetime.now(UTC),
    )


def execute_item(
    provider: Provider,
    model_cfg: ModelConfig,
    template: PromptTemplate,
    task: Task,
    condition: Condition,
    item_id: str,
    fields: Mapping[str, str],
    output_model: type[BaseModel],
    trial_id: int,
    store: RunStore,
) -> ItemOutcome:
    started = datetime.now(UTC)
    try:
        version = provider.resolve_model_version()
    except ProviderError as exc:
        # No pinned version means no valid key and no call: the item is an error.
        log.warning(
            "%s/%s trial %d: cannot pin model version: %s", model_cfg.name, item_id, trial_id, exc
        )
        key = build_key(model_cfg, template, task, condition, item_id, fields, "unpinned", trial_id)
        return ItemOutcome(_error_record(key, started), cached=False, provider_calls=0)
    key = build_key(model_cfg, template, task, condition, item_id, fields, version, trial_id)
    path = store.cache.path_for(key)
    try:
        hit = store.get(key)
    except CacheError as exc:
        log.warning("unreadable cache entry %s: %s", path, exc)
        return ItemOutcome(_error_record(key, started), cached=False, provider_calls=0)
    if hit is not None:
        return ItemOutcome(hit, cached=True, provider_calls=0)

    system = _system_for(model_cfg, template, output_model)
    user = render(template, **fields)
    schema = output_model.model_json_schema()
    calls: list[tuple[CallKind, ChatResponse]] = []
    n_calls = 0

    def call(kind: CallKind, user_msg: str) -> ChatResponse | None:
        nonlocal n_calls
        n_calls += 1
        try:
            resp = provider.complete(ChatRequest(system=system, user=user_msg, json_schema=schema))
        except ProviderError as exc:
            log.warning(
                "%s/%s trial %d: %s call failed: %s", model_cfg.name, item_id, trial_id, kind, exc
            )
            return None
        calls.append((kind, resp))
        return resp

    first = call("primary", user)
    if first is None:
        return ItemOutcome(_error_record(key, started), cached=False, provider_calls=n_calls)
    raw = first.text
    status: Literal["ok", "format_failure"] = "ok"
    repaired = False
    error = _validate(output_model, raw)
    if error is not None:
        second = call("repair", _repair_user(user, raw, error))
        if second is None:
            return ItemOutcome(
                _error_record(key, started, raw), cached=False, provider_calls=n_calls
            )
        raw = second.text
        if _validate(output_model, raw) is None:
            repaired = True
        else:
            status = "format_failure"

    in_tok = sum(r.input_tokens for _, r in calls)
    out_tok = sum(r.output_tokens for _, r in calls)
    record = RunRecord(
        key=key,
        cache_key=cache_key(key),
        status=status,
        raw_response=raw,
        repaired=repaired,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cost_usd=compute_cost(model_cfg, in_tok, out_tok),
        started_at=started,
        finished_at=datetime.now(UTC),
    )
    entries: list[LedgerEntry] = [
        make_entry(
            record,
            model_cfg,
            call_kind=kind,
            input_tokens=r.input_tokens,
            output_tokens=r.output_tokens,
            latency_s=r.latency_s,
        )
        for kind, r in calls
    ]
    try:
        store.record_new(record, model_cfg, entries)
    except CacheError as exc:
        # A different record already exists for this key: nondeterminism or an upstream bug.
        # Never overwrite; this item is an error, the batch carries on.
        log.warning("cache conflict at %s (not overwritten): %s", path, exc)
        return ItemOutcome(_error_record(key, started, raw), cached=False, provider_calls=n_calls)
    return ItemOutcome(record, cached=False, provider_calls=n_calls)


def run_item(
    provider: Provider,
    model_cfg: ModelConfig,
    template: PromptTemplate,
    task: Task,
    condition: Condition,
    item_id: str,
    fields: Mapping[str, str],
    output_model: type[BaseModel],
    trial_id: int,
    store: RunStore,
) -> RunRecord:
    return execute_item(
        provider,
        model_cfg,
        template,
        task,
        condition,
        item_id,
        fields,
        output_model,
        trial_id,
        store,
    ).record


def run_batch(
    provider: Provider,
    model_cfg: ModelConfig,
    template: PromptTemplate,
    task: Task,
    condition: Condition,
    items: Sequence[BatchItem],
    output_model: type[BaseModel],
    trials: int,
    store: RunStore,
    progress: Callable[[str], None] | None = print,
) -> BatchSummary:
    """Items x trials, sequentially. Resumable (cache hits cost no calls); an item's error never
    aborts the batch."""
    summary = BatchSummary()
    total = len(items) * trials
    for item in items:
        for trial in range(trials):
            out = execute_item(
                provider,
                model_cfg,
                template,
                task,
                condition,
                item.item_id,
                item.fields,
                output_model,
                trial,
                store,
            )
            summary.total += 1
            summary.by_status[out.record.status] += 1
            summary.repaired += out.record.repaired
            summary.cached += out.cached
            summary.new += not out.cached
            summary.provider_calls += out.provider_calls
            if progress is not None:
                tag = "cached" if out.cached else "new"
                progress(
                    f"[{summary.total}/{total}] {item.item_id} trial {trial}: "
                    f"{out.record.status} ({tag})"
                )
    return summary
