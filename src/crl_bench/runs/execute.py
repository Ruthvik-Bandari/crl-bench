"""Run a matrix: T1 on the letters, then T2 (the one T2+T3 call) per condition and input kind.

Planning is ``plan_matrix``'s: this module runs the cells that plan says are missing, in plan
order, and never decides on its own what a cell is. The cache makes it resumable (a resume costs
exactly the remaining calls); an ``error`` is retried, a cached ``format_failure`` is not. After
the T1 phase the plan is rebuilt, so the ``#d`` items of letters finished in this very invocation
run in it. A budget is checked before every item.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel

from crl_bench.annotation.tasks import load_canonical
from crl_bench.prompts import PromptTemplate, load_prompt
from crl_bench.providers.base import Provider, ProviderError
from crl_bench.providers.config import ModelConfig
from crl_bench.retrieval.base import ChunkStore
from crl_bench.runs.contexts import (
    LoadedContexts,
    bundle_skips,
    plan_bundle_args,
    usable_bundles,
    usable_metas,
    usable_views,
)
from crl_bench.runs.ledger import LedgerEntry
from crl_bench.runs.matrix import (
    UNKNOWN_VERSION,
    Cell,
    MatrixPlan,
    output_schemas,
    plan_matrix,
    t1_trial0_records,
)
from crl_bench.runs.report import (
    render_run_report,
    report_path,
    require_ignored_output,
    write_report,
)
from crl_bench.runs.runner import (
    BatchItem,
    BatchSummary,
    check_trial_config,
    context_item,
    current_code_sha,
    execute_item,
    gold_items,
    gold_t4_inputs,
    model_items,
    model_t4_inputs,
    remediation_context_item,
    remediation_item,
)
from crl_bench.runs.store import RunStore
from crl_bench.schemas import (
    ClassificationMappingOutput,
    Condition,
    ContextBundle,
    ExtractionOutput,
    GoldLetter,
    RemediationOutput,
    RunMatrix,
    Task,
)


class ExecuteError(ValueError):
    """The run cannot proceed (missing letter text, inconsistent contexts)."""


@dataclass(frozen=True)
class Budget:
    usd: float


@dataclass
class MatrixResult:
    plan: MatrixPlan  # the plan after the run: what is still missing is in ``plan.missing``
    versions: dict[str, str]
    summary: BatchSummary
    budget_stopped: bool = False
    notes: list[str] = field(default_factory=list)


def load_run_texts(
    manifest_dir: Path, interim_dir: Path, export: str, letter_ids: Sequence[str]
) -> dict[str, str]:
    """Canonical letter text (hash-checked against the committed extraction manifest)."""
    found = load_canonical(manifest_dir, interim_dir, export, set(letter_ids))
    missing = sorted(set(letter_ids) - found.keys())
    if missing:
        raise ExecuteError(f"no canonical text for {missing}")
    return {k: v.letter.text for k, v in found.items()}


class _Cells:
    """Runs cells one by one, accumulating the summary; stops at the budget."""

    def __init__(
        self,
        store: RunStore,
        budget: Budget | None,
        summary: BatchSummary,
        progress: Callable[[str], None] | None,
    ) -> None:
        self.store, self.budget, self.summary, self.progress = store, budget, summary, progress
        self.code_sha = current_code_sha()  # once per run
        # Spend of this run: this process writes one ledger file, so read only what is appended
        # after the offset taken now (once), and keep a running total.
        path = store.ledger.writer_path
        self._ledger_path = path
        self._offset = path.stat().st_size if path.exists() else 0
        self._spent = 0.0

    def spent(self) -> float:
        if not self._ledger_path.exists():
            return self._spent
        with self._ledger_path.open("rb") as fh:
            fh.seek(self._offset)
            chunk = fh.read()
        complete = chunk[: chunk.rfind(b"\n") + 1]
        self._offset += len(complete)
        for line in complete.decode("utf-8").splitlines():
            if line.strip():
                self._spent += LedgerEntry.model_validate_json(line).cost_usd
        return self._spent

    def run(
        self,
        provider: Provider,
        cfg: ModelConfig,
        cells: Sequence[Cell],
        lookup: Callable[[Cell], BatchItem],
        template: Callable[[Cell], PromptTemplate],
        out_model: type[BaseModel],
    ) -> bool:
        """True when the budget stopped the run."""
        sm = self.summary
        for n, cell in enumerate(cells, 1):
            if self.budget is not None and self.spent() >= self.budget.usd:
                return True
            item = lookup(cell)
            out = execute_item(
                provider, cfg, template(cell), cell.task, cell.condition, item.item_id,
                item.fields, out_model, cell.trial, self.store, code_sha=self.code_sha,
                key_params=item.key_params,
            )  # fmt: skip
            sm.total += 1
            sm.by_status[out.record.status] += 1
            sm.repaired += out.record.repaired
            sm.cached += out.cached
            sm.new += not out.cached
            sm.provider_calls += out.provider_calls
            if out.record.status == "error":
                sm.errors.append((item.item_id, cell.trial, out.record.error_reason or "unknown"))
            if self.progress is not None:
                tag = "cached" if out.cached else "new"
                self.progress(
                    f"[{cell.model} {n}/{len(cells)}] {item.item_id} trial {cell.trial}: "
                    f"{out.record.status} ({tag})"
                )
        return False


def _by_item_id(items: Mapping[str, BatchItem]) -> Callable[[Cell], BatchItem]:
    def lookup(cell: Cell) -> BatchItem:
        return items[cell.item_id]

    return lookup


def _t2_items(
    m: RunMatrix,
    model: str,
    version: str,
    letters: Sequence[str],
    golds: Sequence[GoldLetter],
    store: RunStore,
    t1_sha: str,
    texts: Mapping[str, str] | None,
    schemas: Mapping[str, Mapping[Task, str]],
    cfgs: Mapping[str, ModelConfig],
) -> dict[str, BatchItem]:
    """The closed-book T2 items by id: gold ``#g`` and this model's ``#d``."""
    base = {i.item_id: i for i in gold_items(golds)}
    if "model" in m.t23_inputs:
        recs = t1_trial0_records(store.cache, m, {model: version}, t1_sha, texts, schemas, cfgs)[
            model
        ]
        base.update({i.item_id: i for i in model_items(list(letters), recs)[0]})
    return base


def _t4_inputs(
    m: RunMatrix,
    model: str,
    version: str,
    letters: Sequence[str],
    golds: Sequence[GoldLetter],
    store: RunStore,
    t1_sha: str,
    texts: Mapping[str, str] | None,
    schemas: Mapping[str, Mapping[Task, str]],
    cfgs: Mapping[str, ModelConfig] | None = None,
) -> dict[str, tuple[str, list[str]]]:
    """item id -> (deficiency quote, FDA requests) for T4: gold ``#g`` and this model's ``#d``
    (the requests of its T1 trial-0 output)."""
    out = gold_t4_inputs(golds)
    if "model" in m.t23_inputs:
        recs = t1_trial0_records(store.cache, m, {model: version}, t1_sha, texts, schemas, cfgs)[
            model
        ]
        out.update(model_t4_inputs(letters, recs))
    return out


def execute_matrix(
    m: RunMatrix,
    letters: Sequence[str],
    *,
    provider_factory: Callable[[str], AbstractContextManager[Provider]],
    cfgs: Mapping[str, ModelConfig],
    store: RunStore,
    texts: Mapping[str, str],
    contexts: LoadedContexts,
    chunk_store: ChunkStore | None,
    golds: Sequence[GoldLetter] = (),
    budget: Budget | None = None,
    progress: Callable[[str], None] | None = print,
    prompts_dir: Path | None = None,
) -> MatrixResult:
    for alias in m.models:
        check_trial_config(cfgs[alias], m.trials)
    missing_text = sorted(set(letters) - texts.keys()) if "T1" in m.tasks else []
    if missing_text:
        raise ExecuteError(f"no letter text for {missing_text}")
    t1 = load_prompt(m.prompts.T1, prompts_dir)
    rag = load_prompt(m.prompts.T2_rag, prompts_dir)
    closed = load_prompt(m.prompts.T2_closed, prompts_dir)
    t4_rag = load_prompt(m.prompts.T4_rag, prompts_dir)
    t4_closed = load_prompt(m.prompts.T4_closed, prompts_dir)

    def t4_template(cell: Cell) -> PromptTemplate:
        return t4_closed if cell.condition is Condition.CLOSED_BOOK else t4_rag

    def t2_template(cell: Cell) -> PromptTemplate:
        return closed if cell.condition is Condition.CLOSED_BOOK else rag

    summary = BatchSummary()
    runner = _Cells(store, budget, summary, progress)
    versions: dict[str, str] = {}
    stopped = False
    for model in m.models:
        mm = m.model_copy(update={"models": [model]})
        with provider_factory(model) as provider:
            try:
                version = provider.resolve_model_version()
            except ProviderError:
                version = "unpinned"
            versions[model] = version
            usable = usable_bundles(contexts, {model: version}, t1.sha256)
            views = usable_views(contexts, {model: version}, t1.sha256)

            def plan(
                mm: RunMatrix = mm,
                model: str = model,
                version: str = version,
                usable: Mapping[tuple[str, Condition], Mapping[str, ContextBundle]] = usable,
            ) -> MatrixPlan:
                return plan_matrix(
                    mm, letters, store.cache, model_versions={model: version},
                    golds=golds, prompts_dir=prompts_dir,
                    texts=texts if "T1" in m.tasks else None,
                    schemas=output_schemas(cfgs), cfgs=cfgs,
                    **plan_bundle_args(contexts, {model: version}, t1.sha256, chunk_store),
                )  # fmt: skip

            if "T1" in m.tasks:
                p1 = plan()
                t1_items = {x: BatchItem(x, {"letter_text": texts[x]}) for x in letters}
                todo = [c for c in p1.cells if c.task is Task.T1_EXTRACTION and c in p1.missing]
                stopped = runner.run(
                    provider, cfgs[model], todo, _by_item_id(t1_items), lambda _c: t1,
                    ExtractionOutput,
                )  # fmt: skip
                if stopped:
                    break
            if "T2" not in m.tasks and "T4" not in m.tasks:
                continue
            base = _t2_items(
                m,
                model,
                version,
                letters,
                golds,
                store,
                t1.sha256,
                texts if "T1" in m.tasks else None,
                output_schemas(cfgs),
                cfgs,
            )
            skips = bundle_skips(contexts, {model: version}, t1.sha256)
            for cond in m.conditions:
                if cond is Condition.CLOSED_BOOK:
                    continue
                # A deficiency the contexts file skipped with a reason (an empty quote) is covered.
                covered = {*usable.get((model, cond), {}), *skips.get((model, cond), {})}
                have_d = {i for i in covered if "#d" in i}
                now_d = {i for i in base if "#d" in i}
                if have_d and have_d != now_d:
                    raise ExecuteError(
                        f"{model} {cond.value}: the frozen #d bundles do not match the current "
                        "T1 trial-0 deficiencies; rebuild them with `retrieval contexts`"
                    )
            made: dict[tuple[Condition, str], BatchItem] = {}

            def lookup(
                cell: Cell,
                model: str = model,
                base: Mapping[str, BatchItem] = base,
                usable: Mapping[tuple[str, Condition], Mapping[str, ContextBundle]] = usable,
                made: dict[tuple[Condition, str], BatchItem] = made,
                views: Mapping[tuple[str, Condition], Mapping[str, str]] = views,
            ) -> BatchItem:
                key = (cell.condition, cell.item_id)
                if key not in made:
                    item = base[cell.item_id]
                    if cell.condition is Condition.CLOSED_BOOK:
                        made[key] = item
                    elif chunk_store is None:
                        raise ExecuteError("a chunk store is needed for retrieval contexts")
                    else:
                        bundle = usable[(model, cell.condition)][cell.item_id]
                        try:
                            made[key] = context_item(
                                bundle,
                                item.fields["deficiency_text"],
                                chunk_store,
                                index_view_version=views[(model, cell.condition)][cell.item_id],
                            )
                        except ValueError as exc:
                            raise ExecuteError(str(exc)) from exc
                return made[key]

            if "T2" in m.tasks:
                p2 = plan()
                todo = [c for c in p2.cells if c.task is Task.T2_CLASSIFICATION and c in p2.missing]
                stopped = runner.run(
                    provider, cfgs[model], todo, lookup, t2_template, ClassificationMappingOutput
                )
                if stopped:
                    break
            if "T4" not in m.tasks:
                continue
            t4_in = _t4_inputs(
                m, model, version, letters, golds, store, t1.sha256,
                texts if "T1" in m.tasks else None, output_schemas(cfgs), cfgs,
            )  # fmt: skip
            t4_made: dict[tuple[Condition, str], BatchItem] = {}

            def lookup_t4(
                cell: Cell,
                model: str = model,
                t4_in: Mapping[str, tuple[str, list[str]]] = t4_in,
                usable: Mapping[tuple[str, Condition], Mapping[str, ContextBundle]] = usable,
                made: dict[tuple[Condition, str], BatchItem] = t4_made,
                views: Mapping[tuple[str, Condition], Mapping[str, str]] = views,
            ) -> BatchItem:
                key = (cell.condition, cell.item_id)
                if key not in made:
                    quote, requests = t4_in[cell.item_id]
                    if cell.condition is Condition.CLOSED_BOOK:
                        made[key] = remediation_item(cell.item_id, quote, requests)
                    elif chunk_store is None:
                        raise ExecuteError("a chunk store is needed for retrieval contexts")
                    else:
                        bundle = usable[(model, cell.condition)][cell.item_id]
                        try:
                            made[key] = remediation_context_item(
                                bundle, quote, requests, chunk_store,
                                index_view_version=views[(model, cell.condition)][cell.item_id],
                            )  # fmt: skip
                        except ValueError as exc:
                            raise ExecuteError(str(exc)) from exc
                return made[key]

            p4 = plan()
            todo4 = [c for c in p4.cells if c.task is Task.T4_REMEDIATION and c in p4.missing]
            stopped = runner.run(
                provider, cfgs[model], todo4, lookup_t4, t4_template, RemediationOutput
            )
            if stopped:
                break
    for alias in m.models:  # a budget stop leaves later models unreached: unknown version
        versions.setdefault(alias, UNKNOWN_VERSION)
    final = plan_matrix(
        m, letters, store.cache, model_versions=versions,
        golds=golds, prompts_dir=prompts_dir, texts=texts if "T1" in m.tasks else None,
        schemas=output_schemas(cfgs), cfgs=cfgs,
        **plan_bundle_args(contexts, versions, t1.sha256),
    )  # fmt: skip
    # No chunk store here on purpose: the report plan matches T4 RAG records through bundle and
    # request hashes, exactly as ``run --offline`` does, so both write the same bytes.
    notes = ["budget reached: the run stopped before the remaining items"] if stopped else []
    return MatrixResult(final, versions, summary, stopped, notes)


def plan_from_cache(
    m: RunMatrix,
    letters: Sequence[str],
    store: RunStore,
    versions: Mapping[str, str],
    contexts: LoadedContexts,
    golds: Sequence[GoldLetter] = (),
    prompts_dir: Path | None = None,
    texts: Mapping[str, str] | None = None,
    chunk_store: ChunkStore | None = None,
    *,
    cfgs: Mapping[str, ModelConfig],
) -> MatrixPlan:
    """The plan from the cache alone (no provider): what ``run --offline`` renders. ``texts``
    (letter text) lets T1 cells check their inputs; without it they are unchecked."""
    return plan_matrix(
        m, letters, store.cache, model_versions=versions, golds=golds, prompts_dir=prompts_dir,
        texts=texts, schemas=output_schemas(cfgs), cfgs=cfgs,
        **plan_bundle_args(
            contexts, versions, load_prompt(m.prompts.T1, prompts_dir).sha256, chunk_store
        ),
    )  # fmt: skip


def write_reports(
    m: RunMatrix,
    matrix_sha256: str,
    plan: MatrixPlan,
    versions: Mapping[str, str],
    cfgs: Mapping[str, ModelConfig],
    store: RunStore,
    contexts: LoadedContexts,
    *,
    reports_dir: Path,
    runs_dir: Path,
    t1_unchecked: bool = False,
    prompts_dir: Path | None = None,
    is_ignored: Callable[[Path], bool] | None = None,
) -> list[Path]:
    """One report per model. The online run and ``--offline`` both end here, so they agree."""
    shas = {"T1": load_prompt(m.prompts.T1, prompts_dir).sha256}
    if "T2" in m.tasks:
        shas["T2_closed"] = load_prompt(m.prompts.T2_closed, prompts_dir).sha256
        shas["T2_rag"] = load_prompt(m.prompts.T2_rag, prompts_dir).sha256
    if "T4" in m.tasks:
        shas["T4_closed"] = load_prompt(m.prompts.T4_closed, prompts_dir).sha256
        shas["T4_rag"] = load_prompt(m.prompts.T4_rag, prompts_dir).sha256
    paths: list[Path] = []
    for model in m.models:
        text = render_run_report(
            m, matrix_sha256, model, cfgs[model], plan, store,
            version=versions[model], contexts=usable_metas(contexts, model, versions, shas["T1"]),
            prompt_shas=shas, t1_unchecked=t1_unchecked,
        )  # fmt: skip
        path = report_path(m, model, reports_dir=reports_dir, runs_dir=runs_dir)
        if m.split == "test":
            require_ignored_output(path, is_ignored)
        write_report(path, text)
        paths.append(path)
    return paths
