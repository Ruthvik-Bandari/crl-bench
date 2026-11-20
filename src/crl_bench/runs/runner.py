"""Task runner: one cached, validated, at-most-one-repair model call per (item, trial).

Trials are independent: the effective seed is ``config seed + trial_id`` (part of the cache key,
sent per request); ``run_batch`` refuses trials > 1 at temperature 0 or without a seed. A model
version must be pinned (contain ``@``) before any call, and it is resolved before the cache
lookup, so a resume with the server down yields errors rather than cache hits.

Statuses:
- ``ok``: valid output, possibly after the single repair.
- ``format_failure``: invalid twice, or truncated (finish_reason=length, no repair).
- ``refusal``: the model refused or the content filter fired (no repair).
- ``error``: provider failure, unpinned model, cache conflict, ledger write failure, context
  overflow (input tokens >= context_window - max_tokens), or suspected truncation (more than 6
  input characters per reported input token): the server may have dropped part of the prompt.

Item id namespaces for T2/T3 (one item per deficiency; the input field is ``deficiency_text``):
- ``<letter_id>#d<idx>``: a deficiency segmented by the model (T1 output), ``idx`` 1-based in the
  model's order.
- ``<letter_id>#g<idx>``: a frozen gold deficiency (the gold-input condition), ``idx`` 1-based in
  gold order. Both builders below make the item fields identically (``{"deficiency_text":
  quote}``), so the two conditions differ only in where the quote came from. The prefixes keep
  the two namespaces disjoint; T1 items are bare ``<letter_id>``.

``ok``, ``format_failure`` and ``refusal`` records are cached. An ``error`` is transient (or a
bug), is returned uncached, and is retried on resume. Every completed provider call is ledgered
immediately with an ``attempt_id``, whatever the item's outcome.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ValidationError

from crl_bench.corpus.chunk import INDEX_VIEW_VERSION
from crl_bench.hashing import cache_key, canonical_json, sha256_text
from crl_bench.prompts import PASSAGES_FIELD, PromptTemplate, neutralize, passages_block, render
from crl_bench.providers.base import ChatRequest, ChatResponse, Provider, ProviderError
from crl_bench.providers.config import ModelConfig
from crl_bench.retrieval.base import ChunkStore
from crl_bench.retrieval.context import build_query
from crl_bench.runs.cache import CacheError
from crl_bench.runs.ledger import compute_cost, make_call_entry
from crl_bench.runs.store import RunStore
from crl_bench.schemas import (
    Condition,
    ContextBundle,
    ExtractionOutput,
    GoldLetter,
    RunKey,
    RunRecord,
    Task,
)

log = logging.getLogger(__name__)

SCHEMA_HEADING: Final = "JSON schema the output must match (field names and types are exact):"
REPAIR_INSTRUCTION: Final = "Return only corrected JSON matching the schema."
_MAX_ERROR_CHARS = 2000
# English text runs about 3 to 4.5 characters per token; far more means the server dropped input.
MAX_CHARS_PER_TOKEN: Final = 6

CallKind = Literal["primary", "repair"]


class TrialConfigError(ValueError):
    """Multiple trials requested with a config that cannot make them independent."""


@dataclass(frozen=True)
class BatchItem:
    item_id: str
    fields: Mapping[str, str]
    # Extra ``RunKey.params`` (RETRIEVAL/ORACLE: corpus_version, retrieval_config_sha256).
    key_params: Mapping[str, str] = field(default_factory=dict)
    # the condition the item was built for; ``run_batch`` requires an exact match
    condition: Condition = Condition.CLOSED_BOOK


DEFICIENCY_FIELD: Final = "deficiency_text"
REQUESTS_FIELD: Final = "fda_requests_text"
NO_REQUESTS: Final = "(none stated)"


def model_item_id(letter_id: str, idx: int) -> str:
    """Item id of the ``idx``-th (1-based) model-segmented deficiency of a letter."""
    return f"{letter_id}#d{idx}"


def gold_item_id(letter_id: str, idx: int) -> str:
    """Item id of the ``idx``-th (1-based) gold deficiency of a letter."""
    return f"{letter_id}#g{idx}"


def deficiency_item(item_id: str, quote: str) -> BatchItem:
    """The T2/T3 batch item for one deficiency quote, whichever namespace the id is in."""
    return BatchItem(item_id, {DEFICIENCY_FIELD: quote}, condition=Condition.CLOSED_BOOK)


def context_item(
    bundle: ContextBundle,
    quote: str,
    store: ChunkStore,
    *,
    index_view_version: str | None = None,
) -> BatchItem:
    """The RETRIEVAL/ORACLE T2/T3 item: the quote plus the rendered passage block, so
    ``input_sha256`` covers the passages. Refuses a quote the bundle was not built from, or a
    store other than the one the bundle was built on. ``index_view_version`` (the bundle meta's,
    C11) must equal this code's ``INDEX_VIEW_VERSION``; it is part of the run key's params."""
    if index_view_version is not None and index_view_version != INDEX_VIEW_VERSION:
        raise ValueError(
            f"{bundle.item_id}: the contexts were built with index view {index_view_version!r}, "
            f"this code is {INDEX_VIEW_VERSION!r}; rebuild them with `retrieval contexts`"
        )
    if bundle.condition is Condition.CLOSED_BOOK:
        raise ValueError(f"{bundle.item_id}: a closed-book run has no context bundle")
    if bundle.chunk_manifest_sha256 != store.chunk_manifest_sha256:
        raise ValueError(f"{bundle.item_id}: the bundle was built on a different chunk store")
    if bundle.query_sha256 != sha256_text(build_query(quote)):
        raise ValueError(f"{bundle.item_id}: the quote is not the one this bundle was built from")
    passages = [(c, store.texts[store.position[c]]) for c in bundle.passage_ids]
    fields = {DEFICIENCY_FIELD: quote, PASSAGES_FIELD: passages_block(passages)}
    if bundle.input_sha256 is not None and bundle.input_sha256 != sha256_text(
        canonical_json(fields)
    ):
        raise ValueError(
            f"{bundle.item_id}: the rendered input does not match the bundle's input_sha256 "
            "(tampered bundle, changed corpus text or other quote); C9"
        )
    return BatchItem(
        bundle.item_id,
        fields,
        {
            "corpus_version": bundle.corpus_version,
            "retrieval_config_sha256": bundle.retrieval_config_sha256,
            "index_view_version": INDEX_VIEW_VERSION,
        },
        bundle.condition,
    )


def requests_text(requests: Sequence[str]) -> str:
    """The numbered request list a T4 prompt shows: ``[0] ...`` per line (the indexes
    ``addresses_requests`` refers to), or ``(none stated)``. ``render`` neutralizes it."""
    if not requests:
        return NO_REQUESTS
    return "\n".join(f"[{i}] {r}" for i, r in enumerate(requests))


def requests_sha256(requests: Sequence[str]) -> str:
    """The key param that pins the request list: the sha256 of its rendered text, so a change to
    the list or to how it is rendered makes a record stale. One definition for the runner and
    the planner."""
    return sha256_text(requests_text(requests))


def gold_t4_inputs(golds: Iterable[GoldLetter]) -> dict[str, tuple[str, list[str]]]:
    """``#g`` item id -> (deficiency quote, FDA request quotes), in gold order."""
    return {
        gold_item_id(g.letter_id, idx): (d.quote, [r.quote for r in d.fda_requests])
        for g in golds
        for idx, d in enumerate(g.deficiencies, 1)
    }


def model_t4_inputs(
    letter_ids: Sequence[str], t1_records: Mapping[tuple[str, int], RunRecord]
) -> dict[str, tuple[str, list[str]]]:
    """``#d`` item id -> (quote, requests) from each letter's first-trial T1 output, in
    ``letter_ids`` order (the same deficiencies and ids as ``model_items``)."""
    out: dict[str, tuple[str, list[str]]] = {}
    for letter_id in letter_ids:
        rec = t1_records.get((letter_id, 0))
        parsed = None if rec is None else parse_t1(rec)
        for idx, d in enumerate(() if parsed is None else parsed.deficiencies, 1):
            out[model_item_id(letter_id, idx)] = (d.quote, list(d.fda_requests))
    return out


def remediation_item(item_id: str, quote: str, requests: Sequence[str]) -> BatchItem:
    """The closed-book T4 item: the deficiency quote and its numbered FDA requests."""
    return BatchItem(
        item_id,
        {DEFICIENCY_FIELD: quote, REQUESTS_FIELD: requests_text(requests)},
        condition=Condition.CLOSED_BOOK,
    )


def remediation_context_item(
    bundle: ContextBundle,
    quote: str,
    requests: Sequence[str],
    store: ChunkStore,
    *,
    index_view_version: str | None = None,
) -> BatchItem:
    """The RETRIEVAL/ORACLE T4 item. ``context_item`` runs first, so every bundle, store, quote,
    ``input_sha256`` and view check applies unchanged; this adds the request list to the fields
    and to the key params (the bundle's ``input_sha256`` covers only the T2 fields)."""
    base = context_item(bundle, quote, store, index_view_version=index_view_version)
    fields = {
        DEFICIENCY_FIELD: base.fields[DEFICIENCY_FIELD],
        REQUESTS_FIELD: requests_text(requests),
        PASSAGES_FIELD: base.fields[PASSAGES_FIELD],
    }
    params = {
        **base.key_params,
        "context_input_sha256": bundle.input_sha256 or sha256_text(canonical_json(base.fields)),
        "requests_sha256": requests_sha256(requests),
    }
    return BatchItem(base.item_id, fields, params, base.condition)


def gold_remediation_items(golds: Iterable[GoldLetter]) -> list[BatchItem]:
    """Gold-input T4 items: ``<letter_id>#g<idx>`` with the gold deficiency's request quotes."""
    return [remediation_item(i, q, r) for i, (q, r) in gold_t4_inputs(golds).items()]


def gold_items(golds: Iterable[GoldLetter]) -> list[BatchItem]:
    """Gold-input T2/T3 items: ``<letter_id>#g<idx>`` for each gold deficiency, in gold order.

    The quote is the gold ``quote`` field unchanged (exactly what a ``#d`` item gets from the
    model's quote); nothing is stripped or normalized.
    """
    return [
        deficiency_item(gold_item_id(g.letter_id, idx), d.quote)
        for g in golds
        for idx, d in enumerate(g.deficiencies, 1)
    ]


def parse_t1(rec: RunRecord) -> ExtractionOutput | None:
    """The T1 output of an ``ok`` record, else None."""
    if rec.status != "ok" or rec.raw_response is None:
        return None
    return ExtractionOutput.model_validate_json(rec.raw_response)


def model_items(
    letter_ids: Sequence[str], t1_records: Mapping[tuple[str, int], RunRecord]
) -> tuple[list[BatchItem], dict[str, str], dict[str, str]]:
    """One ``#d`` item per deficiency of each letter's first-trial T1 output, in ``letter_ids``
    order. Returns (items, item_id -> letter_id, item_id -> the quote the model was given)."""
    items: list[BatchItem] = []
    letters: dict[str, str] = {}
    texts: dict[str, str] = {}
    for letter_id in letter_ids:
        rec = t1_records.get((letter_id, 0))
        out = None if rec is None else parse_t1(rec)
        if out is None:
            continue
        for idx, d in enumerate(out.deficiencies, 1):
            item_id = model_item_id(letter_id, idx)
            items.append(deficiency_item(item_id, d.quote))
            letters[item_id] = letter_id
            texts[item_id] = d.quote
    return items, letters, texts


def model_remediation_items(
    letter_ids: Sequence[str], t1_records: Mapping[tuple[str, int], RunRecord]
) -> tuple[list[BatchItem], dict[str, str], dict[str, str]]:
    """``model_items`` for T4: one ``#d`` item per deficiency of each letter's first-trial T1
    output, with that deficiency's own ``fda_requests``. Same return shape as ``model_items``."""
    inputs = model_t4_inputs(letter_ids, t1_records)
    items = [remediation_item(i, q, r) for i, (q, r) in inputs.items()]
    letters = {i: i.split("#d", 1)[0] for i in inputs}
    return items, letters, {i: q for i, (q, _) in inputs.items()}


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
    errors: list[tuple[str, int, str]] = field(default_factory=list)  # item, trial, reason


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
        f"Your previous output was:\n{neutralize(invalid)}\n\n"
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


def effective_max_tokens(cfg: ModelConfig, task: Task) -> int:
    """Output budget for ``task``: ``task_max_tokens[task]`` if set, else ``params.max_tokens``.

    It is sent with every request, bounds the input (context-overflow rule), and is part of the
    run key's params, so changing the output budget never reuses a cached answer."""
    return cfg.task_max_tokens.get(task.value, cfg.params.max_tokens)


def output_schema_sha256(cfg: ModelConfig, output_model: type[BaseModel]) -> str:
    """Hash of everything besides the template and input that shapes the request's output spec."""
    return sha256_text(
        canonical_json(
            {
                "schema": output_model.model_json_schema(),
                "json_mode": "json_schema" if cfg.supports_json_schema else "json_object",
                "schema_heading": SCHEMA_HEADING,
                "repair_instruction": REPAIR_INSTRUCTION,
            }
        )
    )


_REPO_ROOT: Final = Path(__file__).resolve().parents[3]  # runner.py -> runs, crl_bench, src, root


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        return subprocess.run(  # noqa: S603
            ["git", *args],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
            cwd=cwd,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def current_code_sha(cwd: Path = _REPO_ROOT) -> str | None:
    """``git rev-parse HEAD``, suffixed ``-dirty`` when tracked files have uncommitted changes.

    Untracked files are ignored on purpose (``runs/`` and ``data/`` are git-ignored and scratch
    files do not change committed code). Runs in the package's repo root, not the process cwd, so
    the sha is this code's wherever the CLI is launched. ``CRL_BENCH_CODE_SHA``, when set to a full
    sha, wins (the HPC job exports it for a tree without ``.git``). None when git is missing or the
    package is not inside a checkout.
    """
    env = os.environ.get("CRL_BENCH_CODE_SHA", "").strip().lower()
    if re.fullmatch(r"[0-9a-f]{40}", env):  # HPC copy rsynced without .git: the job exports it
        return env
    sha = _git(["rev-parse", "HEAD"], cwd)
    if not sha:
        return None
    status = _git(["status", "--porcelain", "--untracked-files=no"], cwd)
    return f"{sha}-dirty" if status else sha


class _Unset:
    pass


_UNSET: Final = _Unset()


def trial_seed(cfg: ModelConfig, trial_id: int) -> int | None:
    """The effective seed of a trial: the config seed plus ``trial_id`` (None: unseeded)."""
    return None if cfg.params.seed is None else cfg.params.seed + trial_id


def model_key_params(
    cfg: ModelConfig, task: Task, trial_id: int, seed: int | _Unset | None = _UNSET
) -> tuple[tuple[str, float | int | str | bool | None], ...]:
    """The model-side run key params: temperature, max tokens, seed, trial. Sorted pairs, the
    form a plan cell carries, so a record made under other model params reads as absent."""
    eff = trial_seed(cfg, trial_id) if isinstance(seed, _Unset) else seed
    params = {
        **cfg.params.model_dump(),
        "max_tokens": effective_max_tokens(cfg, task),
        "seed": eff,
        "trial_id": trial_id,
    }
    return tuple(sorted(params.items()))


def build_key(
    cfg: ModelConfig,
    template: PromptTemplate,
    task: Task,
    condition: Condition,
    item_id: str,
    fields: Mapping[str, str],
    model_version: str,
    trial_id: int,
    seed: int | None,
    output_model: type[BaseModel],
    key_params: Mapping[str, str] | None = None,
) -> RunKey:
    """``params`` = config params with the per-trial effective seed, plus ``trial_id`` and any
    ``key_params`` (the retrieval conditions' corpus version and config sha)."""
    params: dict[str, float | int | str | bool | None] = dict(
        model_key_params(cfg, task, trial_id, seed)
    )
    clash = sorted(set(key_params or {}) & set(params))
    if clash:
        raise ValueError(f"key_params may not override reserved params: {clash}")
    params.update(key_params or {})
    return RunKey(
        task=task,
        condition=condition,
        item_id=item_id,
        model=cfg.name,
        model_version=model_version,
        prompt_sha256=template.sha256,
        input_sha256=sha256_text(canonical_json(dict(fields))),
        output_schema_sha256=output_schema_sha256(cfg, output_model),
        params=params,
        trial_id=trial_id,
    )


def _error_record(key: RunKey, started: datetime, reason: str, raw: str | None = None) -> RunRecord:
    return RunRecord(
        key=key,
        cache_key=cache_key(key),
        status="error",
        raw_response=raw,
        error_reason=reason,
        started_at=started,
        finished_at=datetime.now(UTC),
    )


def _version_problem(version: str) -> str | None:
    if "@" not in version:
        return (
            f"model version {version!r} is not pinned (no @digest from the version probe or "
            "explicit revision; hosted models need `revision`)"
        )
    return None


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
    code_sha: str | _Unset | None = _UNSET,
    key_params: Mapping[str, str] | None = None,
) -> ItemOutcome:
    """Version resolution precedes the cache lookup (the key needs the pinned version), so a
    resume while the server is down yields errors, not cache hits."""
    started = datetime.now(UTC)
    attempt_id = uuid.uuid4().hex
    tag = f"{model_cfg.name}/{item_id} trial {trial_id}"
    seed = trial_seed(model_cfg, trial_id)
    try:
        version = provider.resolve_model_version()
        problem = _version_problem(version)
    except ProviderError as exc:
        version, problem = "unpinned", f"cannot pin model version: {exc}"
    if problem is not None:
        log.warning("%s: %s", tag, problem)
        key = build_key(
            model_cfg,
            template,
            task,
            condition,
            item_id,
            fields,
            version,
            trial_id,
            seed,
            output_model,
            key_params,
        )
        return ItemOutcome(_error_record(key, started, problem), cached=False, provider_calls=0)
    key = build_key(
        model_cfg,
        template,
        task,
        condition,
        item_id,
        fields,
        version,
        trial_id,
        seed,
        output_model,
        key_params,
    )
    path = store.cache.path_for(key)
    try:
        hit = store.get(key)
    except CacheError as exc:
        log.warning("unreadable cache entry %s: %s", path, exc)
        return ItemOutcome(
            _error_record(key, started, f"unreadable cache entry: {exc}"),
            cached=False,
            provider_calls=0,
        )
    if hit is not None:
        return ItemOutcome(hit, cached=True, provider_calls=0)

    max_tokens = effective_max_tokens(model_cfg, task)
    system = _system_for(model_cfg, template, output_model)
    user = render(template, **fields)
    schema = output_model.model_json_schema()
    req_params: dict[str, int] = {"max_tokens": max_tokens}
    if seed is not None:
        req_params["seed"] = seed
    calls: list[ChatResponse] = []

    def call(kind: CallKind, user_msg: str) -> ChatResponse | str:
        """Response, or the error text. Every completed call is ledgered at once."""
        try:
            resp = provider.complete(
                ChatRequest(system=system, user=user_msg, json_schema=schema, params=req_params)
            )
        except ProviderError as exc:
            log.warning("%s: %s call failed: %s", tag, kind, exc)
            return f"{kind} call failed: {exc}"
        calls.append(resp)
        try:
            store.ledger.append(
                make_call_entry(
                    key,
                    model_cfg,
                    call_kind=kind,
                    attempt_id=attempt_id,
                    input_tokens=resp.input_tokens,
                    output_tokens=resp.output_tokens,
                    latency_s=resp.latency_s,
                )
            )
        except OSError as exc:
            log.warning("%s: ledger append failed: %s", tag, exc)
            return f"ledger append failed: {exc}"
        window = model_cfg.context_window
        if window is not None and resp.input_tokens >= window - max_tokens:
            return (
                f"context overflow: {resp.input_tokens} input tokens >= context window "
                f"{window} - max_tokens {max_tokens}; the prompt may have "
                "been truncated by the server"
            )
        chars = sum(len(v) for v in fields.values())
        if resp.input_tokens > 0 and chars / resp.input_tokens > MAX_CHARS_PER_TOKEN:
            return (
                f"suspected truncation: {chars} input characters but only {resp.input_tokens} "
                f"input tokens (> {MAX_CHARS_PER_TOKEN} characters per token)"
            )
        return resp

    def fail(reason: str, raw: str | None = None) -> ItemOutcome:
        return ItemOutcome(
            _error_record(key, started, reason, raw), cached=False, provider_calls=len(calls)
        )

    first = call("primary", user)
    if isinstance(first, str):
        return fail(first)
    final = first
    verdict = _judge(first, output_model)
    if verdict.status == "format_failure" and not verdict.terminal:
        second = call("repair", _repair_user(user, first.text, verdict.validation_error or ""))
        if isinstance(second, str):
            return fail(second, first.text)
        final = second
        verdict = _judge(second, output_model)
        verdict = _Verdict(verdict.status, verdict.reason, True, verdict.validation_error)
    status = verdict.status
    repaired = status == "ok" and final is not first
    in_tok = sum(r.input_tokens for r in calls)
    out_tok = sum(r.output_tokens for r in calls)
    record = RunRecord(
        key=key,
        cache_key=cache_key(key),
        status=status,
        raw_response=final.text,
        repaired=repaired,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cost_usd=compute_cost(model_cfg, in_tok, out_tok),
        error_reason=verdict.reason,
        model_digest_full=getattr(provider, "model_digest_full", None),
        server_version=getattr(provider, "server_version", None),
        code_sha=current_code_sha() if isinstance(code_sha, _Unset) else code_sha,
        started_at=started,
        finished_at=datetime.now(UTC),
    )
    try:
        store.cache.put(record)  # False: an identical record was stored concurrently
    except CacheError as exc:
        # A different record already exists for this key: nondeterminism or an upstream bug.
        # Never overwrite; this item is an error, the batch carries on. Calls are ledgered.
        log.warning("cache conflict at %s (not overwritten): %s", path, exc)
        return fail(f"cache conflict: a different record exists at {path}", final.text)
    return ItemOutcome(record, cached=False, provider_calls=len(calls))


@dataclass(frozen=True)
class _Verdict:
    status: Literal["ok", "format_failure", "refusal"]
    reason: str | None = None
    terminal: bool = False  # no repair should follow
    validation_error: str | None = None


def _judge(resp: ChatResponse, output_model: type[BaseModel]) -> _Verdict:
    if resp.refusal is not None or resp.finish_reason == "content_filter":
        return _Verdict("refusal", resp.refusal or "finish_reason=content_filter", True)
    error = _validate(output_model, resp.text)
    if error is None:
        return _Verdict("ok")
    if resp.finish_reason == "length":
        log.warning("output truncated (finish_reason=length); not repairing")
        return _Verdict("format_failure", "finish_reason=length: output truncated", True, error)
    return _Verdict("format_failure", f"invalid output: {error}", False, error)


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


def check_trial_config(model_cfg: ModelConfig, trials: int) -> None:
    if trials > 1 and (model_cfg.params.temperature == 0 or model_cfg.params.seed is None):
        raise TrialConfigError(
            f"{model_cfg.name}: {trials} trials need temperature > 0 and a seed; otherwise they "
            f"are identical copies (temperature={model_cfg.params.temperature}, "
            f"seed={model_cfg.params.seed})"
        )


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
    check_trial_config(model_cfg, trials)
    wrong = [i.item_id for i in items if i.condition is not condition]
    if wrong:
        raise ValueError(f"items built for another condition than {condition.value}: {wrong[:3]}")
    summary = BatchSummary()
    total = len(items) * trials
    code_sha = current_code_sha()  # once per batch, not per call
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
                code_sha=code_sha,
                key_params=item.key_params,
            )
            summary.total += 1
            summary.by_status[out.record.status] += 1
            summary.repaired += out.record.repaired
            summary.cached += out.cached
            summary.new += not out.cached
            summary.provider_calls += out.provider_calls
            if out.record.status == "error":
                summary.errors.append((item.item_id, trial, out.record.error_reason or "unknown"))
            if progress is not None:
                tag = "cached" if out.cached else "new"
                progress(
                    f"[{summary.total}/{total}] {item.item_id} trial {trial}: "
                    f"{out.record.status} ({tag})"
                )
    return summary
