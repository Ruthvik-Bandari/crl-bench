"""The run report: one text-free Markdown file per (matrix, model).

It is a pure function of the plan and the cache and ledger contents: no clock, sorted keys and
ids, so the same inputs give the same bytes (``run --offline`` re-renders what the run wrote).
It carries counts, rates and shas only: never a letter, a quote, a passage or a model answer.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final

from crl_bench.evaluation.retrieval_eval import BANNER
from crl_bench.io import atomic_write_text
from crl_bench.pilot_scored import finalize, pct, percentile, short
from crl_bench.providers.config import ModelConfig
from crl_bench.runs.matrix import Cell, MatrixPlan
from crl_bench.runs.store import RunStore
from crl_bench.schemas import Condition, ContextsMeta, RunMatrix, RunRecord, Task

M3_PARSE_FAILURE_MAX: Final = 0.05
_NAMESPACE: Final = {"letter": "letters", "g": "#g (gold)", "d": "#d (model)"}


class UnignoredOutputError(ValueError):
    """A test-split output would be written somewhere git does not ignore (C1: fail closed)."""


def require_ignored_output(path: Path, is_ignored: Callable[[Path], bool] | None = None) -> None:
    """Refuse a test-split output path that is not git-ignored. A path outside the repository
    counts as not ignored."""
    from crl_bench.runs.contexts import git_ignored

    if not (is_ignored or git_ignored)(path):
        raise UnignoredOutputError(
            f"{path} is not git-ignored; test-split outputs are written only to ignored paths "
            "(for example under runs/reports/)"
        )


def report_path(m: RunMatrix, model: str, *, reports_dir: Path, runs_dir: Path) -> Path:
    """Dev reports are committed under ``reports/``; a test report is git-ignored ``runs/``."""
    root = runs_dir / "reports" if m.split == "test" else reports_dir
    return root / f"run-{m.name}-{model}.md"


def write_report(path: Path, text: str) -> None:
    atomic_write_text(path, text)


def error_bucket(reason: str) -> str:
    """A coarse class of an error reason. Only the class is ever shown: a reason may quote
    server text."""
    for prefix, name in (
        ("context overflow", "context overflow"),
        ("suspected truncation", "suspected truncation"),
        ("cannot pin model version", "unpinned model version"),
        ("model version", "unpinned model version"),
        ("unreadable cache entry", "unreadable cache entry"),
        ("cache conflict", "cache conflict"),
        ("ledger append failed", "ledger write failed"),
        ("primary call failed", "provider call failed"),
        ("repair call failed", "provider call failed"),
    ):
        if reason.startswith(prefix):
            return name
    return "other"


def records_of(
    store: RunStore, cells: Sequence[Cell]
) -> tuple[dict[Cell, RunRecord], Counter[Cell]]:
    """The cached record of each cell, and per cell how many records of other inputs were
    excluded as stale. A record counts only if it matches the cell's expected input hash and
    output schema (when the cell has them); a completed record is preferred over an error one."""
    want: dict[tuple[str, Task, Condition, str, int], list[Cell]] = defaultdict(list)
    for c in cells:
        want[(c.item_id, c.task, c.condition, c.model, c.trial)].append(c)
    found: dict[Cell, RunRecord] = {}
    stale: Counter[Cell] = Counter()
    for rec in sorted(store.cache.iter_records(), key=lambda r: r.cache_key):
        k = rec.key
        for c in want.get((k.item_id, k.task, k.condition, k.model, k.trial_id), ()):
            if k.model_version != c.model_version or k.prompt_sha256 != c.prompt_sha256:
                continue
            if (
                (c.input_sha256 is not None and k.input_sha256 != c.input_sha256)
                or (
                    c.output_schema_sha256 is not None
                    and k.output_schema_sha256 != c.output_schema_sha256
                )
                or any(k.params.get(name) != value for name, value in c.params)
            ):
                stale[c] += 1
                continue
            old = found.get(c)
            if old is None or (old.status == "error" and rec.status != "error"):
                found[c] = rec
    return found, stale


def render_run_report(
    m: RunMatrix,
    matrix_sha256: str,
    model: str,
    cfg: ModelConfig,
    plan: MatrixPlan,
    store: RunStore,
    *,
    version: str,
    contexts: Sequence[ContextsMeta],
    prompt_shas: dict[str, str],
    t1_unchecked: bool = False,
) -> str:
    cells = [c for c in plan.cells if c.model == model]
    recs, stale = records_of(store, cells)
    entries = defaultdict(list)
    attempts: Counter[tuple[str, str, str, str, int]] = Counter()  # calls per cell slot
    # Calls whose key has a cached record completed (or belong to another version, prompt or
    # input); only the rest are attempts that ended without a record. The ledger carries no model
    # version, so a call made under another version that left no record still counts here.
    cached_keys = {r.cache_key for r in store.cache.iter_records()}
    for e in store.ledger.entries():
        entries[e.cache_key].append(e)
        if (
            e.cache_key not in cached_keys
            and e.item_id is not None
            and e.condition is not None
            and e.trial_id is not None
        ):
            attempts[(e.task, e.condition, e.item_id, e.model, e.trial_id)] += 1
    lines: list[str] = []
    w = lines.append
    w(f"# Run report: {m.name} / {model}")
    w("")
    if m.split == "dev":
        w(f"**{BANNER}**")
        w("")
    w("## Provenance")
    w("")
    w(f"- matrix `{m.name}` ({m.split}), file sha256 `{matrix_sha256}`; trials {m.trials}")
    w(f"- model `{model}`, version `{version}`; temperature {cfg.params.temperature}, "
      f"seed {cfg.params.seed}")  # fmt: skip
    for label, vals in (
        ("model digests", {r.model_digest_full for r in recs.values() if r.model_digest_full}),
        ("server versions", {r.server_version for r in recs.values() if r.server_version}),
        ("code shas", {r.code_sha for r in recs.values() if r.code_sha}),
    ):
        w(f"- {label}: {', '.join(f'`{v}`' for v in sorted(vals)) or 'none recorded'}")
    for name, sha in sorted(prompt_shas.items()):
        w(f"- prompt {name} sha256 `{sha}`")
    if t1_unchecked:
        w("- T1 inputs unchecked: no letter text was available; T1 cells match on item, version "
          "and prompt only")  # fmt: skip
    if any(
        c.task is Task.T4_REMEDIATION
        and c.input_sha256 is None
        and c.condition is not Condition.CLOSED_BOOK
        for c in cells
    ):
        w("- T4 RAG inputs checked by bundle and request hash (no corpus text here)")  # fmt: skip
    w(f"- corpus {m.corpus or 'n/a'}; retriever {m.retriever}")
    views = sorted({x.index_view_version for x in contexts})
    cfg_shas = sorted({x.retrieval_config_sha256 for x in contexts})
    w(f"- index view: {', '.join(views) or 'n/a'}")
    w(f"- retrieval config sha256: {', '.join(f'`{s}`' for s in cfg_shas) or 'n/a'}")
    for x in sorted(contexts, key=lambda y: (y.condition.value, y.inputs, y.bundles_sha256)):
        w(f"- contexts {x.condition.value}/{x.inputs}: bundles sha256 `{x.bundles_sha256}`, "
          f"{x.n_items} items, source {x.items_source}"
          + (f", {len(x.skipped)} items without a bundle" if x.skipped else ""))  # fmt: skip
    w("")

    groups: dict[tuple[str, str, str], list[Cell]] = defaultdict(list)
    for c in cells:
        groups[(c.task.value, c.condition.value, _NAMESPACE[c.inputs])].append(c)

    w("## Outcomes per task, condition and input kind")
    w("")
    w(f"First-attempt pass is status ok without the repair call, over completed records (ok, "
      f"format_failure, refusal). Parse-failure rate is format_failure over completed, against the "
      f"M3 threshold of {M3_PARSE_FAILURE_MAX:.0%}. Stale records (made from other inputs than the "
      "current ones) are excluded and counted.")  # fmt: skip
    w("")
    w("| task | condition | inputs | cells | ok | format_failure | refusal | missing | stale "
      "(excluded) | repaired | first-attempt pass | parse failures | M3 |")  # fmt: skip
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    reasons: Counter[tuple[str, str, str, str]] = Counter()
    for key, cs in sorted(groups.items()):
        got = [recs[c] for c in cs if c in recs and recs[c].status != "error"]
        miss = [c for c in cs if c not in recs or recs[c].status == "error"]
        n = Counter(r.status for r in got)
        done = len(got)
        first = sum(1 for r in got if r.status == "ok" and not r.repaired)
        for c in miss:
            r = recs.get(c)
            slot = (c.task.value, c.condition.value, c.item_id, c.model, c.trial)
            tried = attempts.get(slot, 0)
            if r is not None:
                why = "error: " + short(error_bucket(r.error_reason or ""))
            elif tried:
                why = f"error: attempted ({tried} call(s)), no completed record"
            else:
                why = "absent"
            reasons[(*key, why)] += 1
        ff = n["format_failure"]
        # BUILD_PLAN section 4, week 4, M3 ("parse failures <5%"): format_failure over completed
        # answers (ok + format_failure + refusal), counted after the one repair.
        m3 = "n/a" if done == 0 else ("within" if ff / done <= M3_PARSE_FAILURE_MAX else "ABOVE")
        w(f"| {' | '.join(key)} | {len(cs)} | {n['ok']} | {ff} | {n['refusal']} | {len(miss)} "
          f"| {sum(stale[c] for c in cs)} | {sum(1 for r in got if r.repaired)} "
          f"| {pct(first, done)} | {pct(ff, done)} "
          f"| {m3} |")  # fmt: skip
    w("")
    w("Missing cells by reason:")
    w("")
    if reasons:
        w("| task | condition | inputs | reason | cells |")
        w("|---|---|---|---|---|")
        for (t, cd, ns, why), count in sorted(reasons.items()):
            w(f"| {t} | {cd} | {ns} | {why.replace('|', '/')} | {count} |")
    else:
        w("none")
    w("")

    w("## Calls, latency and cost (ledger)")
    w("")
    w("| task | condition | inputs | calls | input tokens | output tokens | latency p50 s "
      "| latency p95 s | cost USD |")  # fmt: skip
    w("|---|---|---|---|---|---|---|---|---|")
    for key, cs in sorted(groups.items()):
        es = [e for c in cs if c in recs for e in entries.get(recs[c].cache_key, [])]
        lat = [e.latency_s for e in es]
        w(f"| {' | '.join(key)} | {len(es)} | {sum(e.input_tokens for e in es)} "
          f"| {sum(e.output_tokens for e in es)} | {percentile(lat, 50):.2f} "
          f"| {percentile(lat, 95):.2f} | {sum(e.cost_usd for e in es):.4f} |")  # fmt: skip
    w("")

    w("## Pending and skipped")
    w("")
    pending = plan.pending_d.get(model, [])
    w(f"- pending #d: {len(pending)} letters have no T1 trial 0 yet"
      + (f": {', '.join(pending)}" if pending else ""))  # fmt: skip
    skipped = Counter((s.condition.value, s.reason) for s in plan.skipped if s.model == model)
    for (cond, why), count in sorted(skipped.items()):
        w(f"- skipped {count} items: {cond}: {why}")
    return finalize("\n".join(lines) + "\n")
