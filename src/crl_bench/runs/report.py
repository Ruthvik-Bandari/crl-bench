"""The run report: one text-free Markdown file per (matrix, model).

It is a pure function of the plan and the cache and ledger contents: no clock, sorted keys and
ids, so the same inputs give the same bytes (``run --offline`` re-renders what the run wrote).
It carries counts, rates and shas only: never a letter, a quote, a passage or a model answer.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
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


def report_path(m: RunMatrix, model: str, *, reports_dir: Path, runs_dir: Path) -> Path:
    """Dev reports are committed under ``reports/``; a test report is git-ignored ``runs/``."""
    root = runs_dir / "reports" if m.split == "test" else reports_dir
    return root / f"run-{m.name}-{model}.md"


def write_report(path: Path, text: str) -> None:
    atomic_write_text(path, text)


def _records_of(store: RunStore, cells: Sequence[Cell]) -> dict[Cell, RunRecord]:
    """The cached record of each cell (a completed one over an error one), deterministic."""
    want: dict[tuple[str, Task, Condition, str, int], list[Cell]] = defaultdict(list)
    for c in cells:
        want[(c.item_id, c.task, c.condition, c.model, c.trial)].append(c)
    found: dict[Cell, RunRecord] = {}
    for rec in sorted(store.cache.iter_records(), key=lambda r: r.cache_key):
        k = rec.key
        for c in want.get((k.item_id, k.task, k.condition, k.model, k.trial_id), ()):
            if k.model_version != c.model_version or k.prompt_sha256 != c.prompt_sha256:
                continue
            old = found.get(c)
            if old is None or (old.status == "error" and rec.status != "error"):
                found[c] = rec
    return found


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
    notes: Sequence[str] = (),
) -> str:
    cells = [c for c in plan.cells if c.model == model]
    recs = _records_of(store, cells)
    entries = defaultdict(list)
    for e in store.ledger.entries():
        entries[e.cache_key].append(e)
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
    w(f"- corpus {m.corpus or 'n/a'}; retriever {m.retriever}")
    views = sorted({x.index_view_version for x in contexts})
    cfg_shas = sorted({x.retrieval_config_sha256 for x in contexts})
    w(f"- index view: {', '.join(views) or 'n/a'}")
    w(f"- retrieval config sha256: {', '.join(f'`{s}`' for s in cfg_shas) or 'n/a'}")
    for x in sorted(contexts, key=lambda y: (y.condition.value, y.inputs, y.bundles_sha256)):
        w(f"- contexts {x.condition.value}/{x.inputs}: bundles sha256 `{x.bundles_sha256}`, "
          f"{x.n_items} items, source {x.items_source}")  # fmt: skip
    w("")

    groups: dict[tuple[str, str, str], list[Cell]] = defaultdict(list)
    for c in cells:
        groups[(c.task.value, c.condition.value, _NAMESPACE[c.inputs])].append(c)

    w("## Outcomes per task, condition and input kind")
    w("")
    w(f"First-attempt pass is status ok without the repair call, over completed records (ok, "
      f"format_failure, refusal). Parse-failure rate is format_failure over completed, against the "
      f"M3 threshold of {M3_PARSE_FAILURE_MAX:.0%}.")  # fmt: skip
    w("")
    w("| task | condition | inputs | cells | ok | format_failure | refusal | missing | repaired "
      "| first-attempt pass | parse failures | M3 |")  # fmt: skip
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    reasons: Counter[tuple[str, str, str, str]] = Counter()
    for key, cs in sorted(groups.items()):
        got = [recs[c] for c in cs if c in recs and recs[c].status != "error"]
        miss = [c for c in cs if c not in recs or recs[c].status == "error"]
        n = Counter(r.status for r in got)
        done = len(got)
        first = sum(1 for r in got if r.status == "ok" and not r.repaired)
        for c in miss:
            r = recs.get(c)
            why = "error: " + short(r.error_reason or "unknown") if r else "absent"
            reasons[(*key, why)] += 1
        ff = n["format_failure"]
        m3 = "n/a" if done == 0 else ("within" if ff / done <= M3_PARSE_FAILURE_MAX else "ABOVE")
        w(f"| {' | '.join(key)} | {len(cs)} | {n['ok']} | {ff} | {n['refusal']} | {len(miss)} "
          f"| {sum(1 for r in got if r.repaired)} | {pct(first, done)} | {pct(ff, done)} "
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
    for note in notes:
        w(f"- {note}")
    return finalize("\n".join(lines) + "\n")
