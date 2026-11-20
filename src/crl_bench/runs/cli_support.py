"""The orchestration behind ``crl-bench run`` (kept out of ``cli.py``, which only parses options).

Order, which is the safety contract: paid guard (real runs only), then the dry-run (which reads
only committed manifests and the cache), or the C2 gate (``resolve_letters``) before any letter
text, contexts or provider, then ``--offline`` (cache only, refuses an incomplete cache) or the
executor.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from pathlib import Path

from crl_bench.pilot import NoCachedVersionError, OfflineIncompleteError, discover_model_version
from crl_bench.prompts import load_prompt
from crl_bench.providers.base import Provider
from crl_bench.providers.config import ModelConfig
from crl_bench.providers.guard import check_billing, is_paid
from crl_bench.retrieval.base import ChunkStore
from crl_bench.runs.contexts import load_contexts
from crl_bench.runs.execute import (
    Budget,
    ExecuteError,
    execute_matrix,
    load_run_texts,
    plan_from_cache,
    write_reports,
)
from crl_bench.runs.matrix import dry_run, resolve_letters
from crl_bench.runs.report import error_bucket, require_ignored_output
from crl_bench.runs.store import RunStore
from crl_bench.schemas import Condition, RunMatrix


def texts_or_none(
    manifest_dir: Path, interim_dir: Path, export: str, ids: Sequence[str]
) -> dict[str, str] | None:
    """Canonical letter text, or None on a clone without data/interim (inputs then unchecked)."""
    try:
        return load_run_texts(manifest_dir, interim_dir, export, ids)
    except (OSError, ExecuteError):
        return None


def run_matrix(
    m: RunMatrix,
    matrix_sha: str,
    cfgs: Mapping[str, ModelConfig],
    *,
    dry: bool,
    offline: bool,
    allow_paid: bool,
    budget_usd: float | None,
    model_version: str | None,
    runs_dir: Path,
    manifest_dir: Path,
    gold_dir: Path,
    contexts_dir: Path,
    interim_dir: Path,
    corpus_dir: Path,
    retrieval_config: Path,
    reports_dir: Path,
    export: str,
    tag_exists: Callable[[str], bool],
    provider_factory: Callable[[str], AbstractContextManager[Provider]],
    echo: Callable[[str], None],
    echo_err: Callable[[str], None],
    is_ignored: Callable[[Path], bool] | None = None,
) -> None:
    if m.split == "test" and not dry:
        # C1, fail closed: the cache, ledger and reports of a test run must be git-ignored, and
        # that is checked before any provider call, not after the whole run has been paid for.
        for sub in ("cache", "ledger", "reports"):
            require_ignored_output(runs_dir / sub, is_ignored)
    if not dry and not offline:
        for alias in m.models:
            check_billing(cfgs[alias], allow_paid=allow_paid, budget_usd=budget_usd)
    if dry:
        lines = dry_run(
            m, cfgs, RunStore(runs_dir), manifest_dir=manifest_dir, gold_dir=gold_dir,
            export=export, tag_exists=tag_exists, model_version=model_version,
            contexts_loader=lambda: load_contexts(
                m, manifest_dir=manifest_dir, contexts_root=contexts_dir
            ),
            texts_of=lambda ids: texts_or_none(manifest_dir, interim_dir, export, ids),
        )  # fmt: skip
        for line in lines:
            echo(line)
        for alias in m.models:
            echo(f"billing {alias}: {'PAID' if is_paid(cfgs[alias]) else 'local'}")
        return
    store = RunStore(runs_dir)
    resolved = resolve_letters(  # C2 gate: before any provider or letter text
        m, manifest_dir=manifest_dir, gold_dir=gold_dir, export=export, tag_exists=tag_exists
    )
    loaded = load_contexts(m, manifest_dir=manifest_dir, contexts_root=contexts_dir)
    t1_unchecked = False
    if offline:
        t1_template = load_prompt(m.prompts.T1)
        versions: dict[str, str] = {}
        for alias in m.models:
            try:
                versions[alias] = model_version or discover_model_version(
                    store.cache, alias, t1_template, resolved.letter_ids
                )
            except NoCachedVersionError:
                versions[alias] = "unknown"
        have = texts_or_none(manifest_dir, interim_dir, export, resolved.letter_ids)
        t1_unchecked = "T1" in m.tasks and have is None
        plan = plan_from_cache(
            m, resolved.letter_ids, store, versions, loaded, resolved.golds, texts=have, cfgs=cfgs
        )
        pending = sum(len(v) for v in plan.pending_d.values())
        if "unknown" in versions.values() or plan.missing or pending:
            raise OfflineIncompleteError(
                f"--offline needs a complete cache: {len(plan.missing)} of {len(plan.cells)} "
                f"planned cells absent or error, {pending} letters without T1 trial 0, "
                f"versions {sorted(set(versions.values()))}; nothing written "
                "(see `run --dry-run`, or run without --offline)"
            )
        summary_line = "offline: 0 provider calls"
    else:
        texts = (
            load_run_texts(manifest_dir, interim_dir, export, resolved.letter_ids)
            if "T1" in m.tasks
            else {}
        )
        chunk_store = None
        if set(m.conditions) != {Condition.CLOSED_BOOK}:
            from crl_bench.corpus.config import load_retrieval_config

            rcfg, _ = load_retrieval_config(retrieval_config)
            chunk_store = ChunkStore.load(corpus_dir, manifest_dir, str(m.corpus), rcfg.pit)
        result = execute_matrix(
            m, resolved.letter_ids, provider_factory=provider_factory, cfgs=cfgs, store=store,
            texts=texts, contexts=loaded, chunk_store=chunk_store, golds=resolved.golds,
            budget=Budget(budget_usd) if budget_usd is not None else None,
        )  # fmt: skip
        versions, plan = result.versions, result.plan
        for note in result.notes:
            echo_err(note)
        for item_id, trial, reason in result.summary.errors[:20]:
            echo_err(f"error: {item_id} trial {trial}: {error_bucket(reason)}")
        s = result.summary
        summary_line = (
            f"{s.total} cells run: {s.new} new, {s.cached} cached, {s.provider_calls} calls; "
            f"{dict(sorted(s.by_status.items()))}"
        )
    paths = write_reports(
        m, matrix_sha, plan, versions, cfgs, store, loaded, reports_dir=reports_dir,
        runs_dir=runs_dir, t1_unchecked=t1_unchecked, is_ignored=is_ignored,
    )  # fmt: skip
    echo(summary_line)
    for path in paths:
        echo(f"wrote {path}")
