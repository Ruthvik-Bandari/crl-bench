"""``crl-bench verify run``: score the support of every ok, non-abstained T4 RAG record.

Orchestration only; the verifier is injected (MiniCheck in the CLI, the fake in tests). The
output is counts and wall time: no score is ever printed (C-11: scores stay in the git-ignored
verifier cache until the labels are in). Closed-book T4 records are never verified (C-1).
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from crl_bench.pilot import NoCachedVersionError, discover_model_version
from crl_bench.prompts import load_prompt
from crl_bench.providers.config import ModelConfig
from crl_bench.retrieval.base import ChunkStore
from crl_bench.runs.contexts import LoadedContexts, usable_bundles
from crl_bench.runs.execute import plan_from_cache
from crl_bench.runs.matrix import MatrixError, ResolvedLetters
from crl_bench.runs.report import records_of
from crl_bench.runs.store import RunStore
from crl_bench.schemas import Condition, RemediationOutput, RunMatrix, Task
from crl_bench.verification.base import Verifier
from crl_bench.verification.support import VerifierCache, score_plan


@dataclass(frozen=True)
class VerifySummary:
    records: int  # ok, non-abstained T4 RAG records scored
    skipped_abstain: int
    skipped_not_ok: int  # records whose status is not ok (format failure, refusal, error)
    pairs: int  # (premise, claim) pairs
    cached: int
    new: int
    truncated: int  # claims with at least one truncated pair
    seconds: float

    def lines(self) -> list[str]:
        return [
            f"records {self.records} (skipped: abstained {self.skipped_abstain}, "
            f"not ok {self.skipped_not_ok})",
            f"pairs {self.pairs}: cached {self.cached}, new {self.new}, "
            f"claims with truncated input {self.truncated}",
            f"wall time {self.seconds:.1f} s",
        ]


def verify_matrix(
    m: RunMatrix,
    resolved: ResolvedLetters,
    store: RunStore,
    contexts: LoadedContexts,
    chunk_store: ChunkStore,
    verifier: Verifier,
    cache: VerifierCache,
    *,
    conditions: tuple[Condition, ...],
    cfgs: Mapping[str, ModelConfig],
    versions: Mapping[str, str] | None = None,
    prompts_dir: Path | None = None,
) -> VerifySummary:
    """Score the current (non-stale) cells' records of ``conditions`` (RETRIEVAL, ORACLE)."""
    if "T4" not in m.tasks:
        raise MatrixError(f"matrix {m.name!r} has no T4 task")
    if Condition.CLOSED_BOOK in conditions or not conditions:
        raise MatrixError("the verifier runs on retrieval and oracle T4 records only (C-1)")
    t1 = load_prompt(m.prompts.T1, prompts_dir)
    vers: dict[str, str] = dict(versions or {})
    for alias in m.models:
        if alias in vers:
            continue
        try:
            vers[alias] = discover_model_version(store.cache, alias, t1, resolved.letter_ids)
        except NoCachedVersionError:
            vers[alias] = "unknown"
    plan = plan_from_cache(m, resolved.letter_ids, store, vers, contexts, resolved.golds, cfgs=cfgs)
    cells = [
        c
        for c in plan.cells
        if c.task is Task.T4_REMEDIATION and c.condition in conditions and c not in plan.missing
    ]
    recs, _stale = records_of(store, cells)
    usable = usable_bundles(contexts, vers, t1.sha256)
    started = time.monotonic()
    n_records = abstained = not_ok = pairs = cached = new = truncated = 0
    for cell in sorted(cells, key=lambda c: (c.model, c.condition.value, c.item_id, c.trial)):
        rec = recs.get(cell)
        if rec is None or rec.status != "ok" or rec.raw_response is None:
            not_ok += 1
            continue
        out = RemediationOutput.model_validate_json(rec.raw_response)
        if out.status.value == "abstain":
            abstained += 1
            continue
        bundle = usable[(cell.model, cell.condition)][cell.item_id]
        res = score_plan(
            out,
            bundle.passage_ids,
            lambda cid: chunk_store.texts[chunk_store.position[cid]],
            verifier,
            cache,
        )
        n_records += 1
        cached += res.n_cached
        new += res.n_new
        pairs += res.n_cached + res.n_new
        truncated += sum(c.truncated for a in res.actions for c in a.claims)
    return VerifySummary(n_records, abstained, not_ok, pairs, cached, new, truncated,
                         time.monotonic() - started)  # fmt: skip
