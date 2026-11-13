"""Run matrices (``configs/runs.yaml``): load, split gating, and the plan of what a run would do.

``plan_matrix`` touches no network and no provider: it reads the cache and says, per
(task, condition, model), how many cells exist, how many are cached and how many are missing.
Item namespaces are the runner's: T1 items are bare letter ids, ``#g`` items come from gold and
``#d`` items from the cached first-trial T1 output of the same model.

Test-split safety (C2): a test matrix resolves no letters unless frozen gold loads and the tag
``gold-<version>`` exists. There is no override.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

import yaml
from pydantic import BaseModel, ValidationError

from crl_bench.annotation.freeze import GoldError, load_gold
from crl_bench.annotation.sample import sample_path
from crl_bench.annotation.split import load_split
from crl_bench.evaluation.retrieval_eval import (
    DEFAULT_EXPORT,
    RetrievalEvalError,
    guard_dev_letters,
    load_dev_gold,
    pilot_letters,
)
from crl_bench.hashing import canonical_json, sha256_bytes, sha256_text
from crl_bench.pilot import NoCachedVersionError, discover_model_version
from crl_bench.prompts import PromptTemplate, load_prompt
from crl_bench.providers.config import ModelConfig
from crl_bench.retrieval.context import build_query
from crl_bench.runs.cache import ResponseCache
from crl_bench.runs.ledger import compute_cost
from crl_bench.runs.missing import ExpectedRun, ParamValue, missing_runs
from crl_bench.runs.runner import (
    _REPO_ROOT,
    _git,
    effective_max_tokens,
    gold_items,
    gold_remediation_items,
    gold_t4_inputs,
    model_items,
    model_key_params,
    model_remediation_items,
    model_t4_inputs,
    output_schema_sha256,
    remediation_context_item,
    requests_sha256,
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
    RunRecord,
    Task,
)

if TYPE_CHECKING:
    from crl_bench.retrieval.base import ChunkStore
    from crl_bench.runs.contexts import LoadedContexts

DEFAULT_MATRIX_PATH: Final = Path("configs/runs.yaml")
UNKNOWN_VERSION: Final = "unknown"
CALLS_PER_CELL: Final = 2  # the primary call plus at most one repair
# Assumed ceiling on deficiencies per letter, only to bound the T2 calls of letters whose T1
# output is not cached yet (their #d items do not exist). Not measured; raise it if T1 exceeds it.
ASSUMED_MAX_DEFICIENCIES: Final = 25
NO_BUNDLE_QUOTE: Final = (
    "no bundle: quote changed since it was built: "
    "run `crl-bench retrieval contexts --matrix {matrix}`"
)
NO_BUNDLE: Final = "no bundle: run `crl-bench retrieval contexts --matrix {matrix}`"

Inputs = Literal["letter", "g", "d"]


class MatrixError(ValueError):
    """The matrix file is unreadable, lacks the named matrix, or an entry is invalid."""


class TestGateError(RetrievalEvalError):
    """A test-split matrix was refused: frozen gold or its tag is missing (C2)."""

    __test__ = False  # not a pytest class


def load_matrix(
    path: Path, name: str, *, allow_unannotated_dev: bool = False
) -> tuple[RunMatrix, str]:
    """The named matrix and the sha256 of the file's bytes. ``allow_unannotated_dev`` is the
    C3 flag; it is never read from the file."""
    raw_bytes = path.read_bytes()
    try:
        raw = yaml.safe_load(raw_bytes)
    except yaml.YAMLError as exc:
        raise MatrixError(
            f"{path}: invalid YAML ({getattr(exc, 'problem', None) or 'syntax'})"
        ) from None
    if not isinstance(raw, dict) or not isinstance(raw.get(name), dict):
        known = sorted(raw) if isinstance(raw, dict) else []
        raise MatrixError(f"{path}: no matrix {name!r}; known: {known}")
    try:
        matrix = RunMatrix.model_validate(
            {**raw[name], "name": name, "allow_unannotated_dev": allow_unannotated_dev}
        )
    except ValidationError as exc:
        problems = "; ".join(
            e["msg"].removeprefix("Value error, ")
            for e in exc.errors(include_input=False, include_url=False)
        )
        raise MatrixError(f"{path}: invalid matrix {name!r}: {problems}") from exc
    return matrix, sha256_bytes(raw_bytes)


def matrix_from_items(spec: str, condition: Condition, corpus: str, retriever: str) -> RunMatrix:
    """A one-off gold-input matrix for ``retrieval contexts --items``: ``gold:<version>:<split>``
    (frozen gold; test goes through the C2 gate) or ``dev-gold:<path>`` (an unfrozen dev file)."""
    kind, _, rest = spec.partition(":")
    base: dict[str, object] = {
        "name": "items",
        "tasks": ["T2"],
        "t23_inputs": ["gold"],
        "conditions": [condition.value],
        "models": ["items"],
        "trials": 1,
        "corpus": corpus,
        "retriever": retriever,
    }
    try:
        if kind == "dev-gold" and rest:
            return RunMatrix.model_validate(
                {**base, "split": "dev", "letters": "gold", "dev_gold": rest}
            )
        version, _, split = rest.partition(":")
        if kind == "gold" and version and split in ("dev", "test"):
            letters = "gold" if split == "dev" else "sample"
            return RunMatrix.model_validate(
                {**base, "split": split, "letters": letters, "gold": version}
            )
    except ValidationError as exc:
        raise MatrixError("invalid --items: " + "; ".join(e["msg"] for e in exc.errors())) from exc
    raise MatrixError("--items must be gold:<version>:<dev|test> or dev-gold:<path>")


def git_tag_exists(tag: str) -> bool:
    """Whether the repo this code lives in has the tag (not the process cwd's repo)."""
    return bool(_git(["rev-parse", "-q", "--verify", f"refs/tags/{tag}"], _REPO_ROOT))


def require_default_split_inputs(
    split: str, what: str, *, manifest_dir: Path, gold_dir: Path, export: str
) -> None:
    """C2: an operation on the test split reads the repo's own frozen gold and split, never a
    redirected copy (``what`` names the operation in the message)."""
    if split == "test" and (
        manifest_dir != Path("data/manifests")
        or gold_dir != Path("data/gold")
        or export != DEFAULT_EXPORT
    ):
        raise TestGateError(
            f"{what} refused: --manifest-dir, --gold-dir and --export "
            "must stay at their defaults (the gate reads the repo's frozen gold)"
        )


def require_default_inputs(
    m: RunMatrix, *, manifest_dir: Path, gold_dir: Path, export: str
) -> None:
    """C2 for a matrix."""
    require_default_split_inputs(
        m.split, f"test matrix {m.name!r}", manifest_dir=manifest_dir, gold_dir=gold_dir,
        export=export,
    )  # fmt: skip


# --- letters --------------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedLetters:
    letter_ids: list[str]  # sorted
    golds: list[GoldLetter]  # gold of those letters (empty when the matrix has none)


def resolve_letters(
    m: RunMatrix,
    *,
    manifest_dir: Path,
    gold_dir: Path,
    export: str = DEFAULT_EXPORT,
    tag_exists: Callable[[str], bool],
    label: str | None = None,
) -> ResolvedLetters:
    """The letters a matrix runs on. Dev letters are checked against the split and the gold
    sample; test letters need frozen gold and its tag (``TestGateError``)."""
    if m.split == "test":
        return _resolve_test(m, manifest_dir, gold_dir, export, tag_exists, label)
    golds: list[GoldLetter] = []
    if m.letters == "pilot":
        ids = pilot_letters(manifest_dir, export)
    elif m.letters == "gold":
        golds = load_dev_gold(
            gold_version=m.gold,
            dev_gold_path=m.dev_gold,
            manifest_dir=manifest_dir,
            export=export,
            gold_dir=gold_dir,
        )
        ids = [g.letter_id for g in golds]
    else:  # "all", allowed only with allow_unannotated_dev (C3)
        ids = [str(i) for i in load_split(manifest_dir, export)["letter_ids"]["dev"]]
    guard_dev_letters(ids, manifest_dir, export, purpose="run")
    return ResolvedLetters(sorted(ids), sorted(golds, key=lambda g: g.letter_id))


def unannotated_test_letters(
    manifest_dir: Path, export: str, gold_letter_ids: Collection[str]
) -> list[str]:
    """The one definition of "unannotated": test letters minus the gold letters and minus the
    planned gold-sample file's letters (annotated or not yet, they stay the headline set)."""
    test_ids = {str(i) for i in load_split(manifest_dir, export)["letter_ids"]["test"]}
    planned = sample_path(manifest_dir, export)
    planned_ids = (
        {str(i) for i in json.loads(planned.read_text("utf-8"))["letter_ids"]}
        if planned.is_file()
        else set()
    )
    return sorted(test_ids - set(gold_letter_ids) - planned_ids)


def _resolve_test(
    m: RunMatrix,
    manifest_dir: Path,
    gold_dir: Path,
    export: str,
    tag_exists: Callable[[str], bool],
    label: str | None = None,
) -> ResolvedLetters:
    who = label or f"test matrix {m.name!r}"
    version = str(m.gold)
    try:
        golds = load_gold(version, "test", gold_dir=gold_dir, manifest_dir=manifest_dir)
    except (GoldError, OSError, KeyError, ValueError) as exc:
        raise TestGateError(
            f"{who} refused: frozen gold {version!r} does not load ({exc}); "
            "no test-split operation runs before the freeze (C2)"
        ) from exc
    if not tag_exists(f"gold-{version}"):
        raise TestGateError(f"{who} refused: git tag gold-{version} does not exist (C2)")
    sample = sorted(g.letter_id for g in golds)
    if m.letters == "sample":
        return ResolvedLetters(sample, sorted(golds, key=lambda g: g.letter_id))
    return ResolvedLetters(unannotated_test_letters(manifest_dir, export, sample), [])


# --- the plan -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Cell:
    item_id: str
    task: Task
    condition: Condition
    model: str
    trial: int
    inputs: Inputs
    model_version: str
    prompt_sha256: str
    # sha256 of the item's rendered input; None when it cannot be computed (clean clone, no
    # letter text), and then the cell matches on item, version and prompt only.
    input_sha256: str | None = None
    # the key params a record must carry: the model's (temperature, seed, max tokens, trial) and,
    # for retrieval conditions, the frozen contexts meta's. A changed value reads as absent.
    params: tuple[tuple[str, ParamValue], ...] = ()
    # the output_schema_sha256 a record must carry (None: not checked), so a changed output
    # schema or json mode reads as absent in the plan, as it already does for the runner's key
    output_schema_sha256: str | None = None

    def expected(self) -> ExpectedRun:
        return ExpectedRun(
            self.item_id,
            self.task,
            self.condition,
            self.model,
            self.trial,
            self.model_version,
            self.prompt_sha256,
            self.input_sha256,
            self.params or None,
            self.output_schema_sha256,
        )

    @property
    def group(self) -> tuple[str, str, str]:
        return (self.task.value, self.condition.value, self.model)


@dataclass(frozen=True)
class Skipped:
    item_id: str
    condition: Condition
    model: str
    reason: str


@dataclass(frozen=True)
class MatrixPlan:
    cells: list[Cell]
    pending_d: dict[str, list[str]]  # model -> letters with no usable T1 trial 0 (no #d items yet)
    skipped: list[Skipped]
    missing: dict[Cell, Literal["absent", "error"]] = field(default_factory=dict)

    def cached(self, cell: Cell) -> bool:
        return cell not in self.missing


def fields_sha256(fields: Mapping[str, str]) -> str:
    """The run key's ``input_sha256`` of an item's rendered fields."""
    return sha256_text(canonical_json(dict(fields)))


def t1_trial0_records(
    cache: ResponseCache,
    m: RunMatrix,
    versions: Mapping[str, str],
    t1_sha: str,
    texts: Mapping[str, str] | None = None,
    schemas: Mapping[str, Mapping[Task, str]] | None = None,
    cfgs: Mapping[str, ModelConfig] | None = None,
) -> dict[str, dict[tuple[str, int], RunRecord]]:
    """Usable T1 trial-0 records per model; with ``texts``, only those made from the current
    letter text (a record of an older text is stale and does not feed ``#d`` items); with
    ``schemas`` (``output_schemas(cfgs)``), only those of the model's current T1 output schema;
    with ``cfgs``, only those made under the model's current params."""
    out: dict[str, dict[tuple[str, int], RunRecord]] = {a: {} for a in m.models}
    # Several records can share a slot (other letter text); the smallest cache key wins.
    for rec in sorted(cache.iter_records(), key=lambda r: r.cache_key):
        k = rec.key
        if (
            k.task is Task.T1_EXTRACTION
            and k.condition is Condition.CLOSED_BOOK
            and k.trial_id == 0
            and rec.status == "ok"
            and k.model in out
            and k.model_version == versions.get(k.model, UNKNOWN_VERSION)
            and k.prompt_sha256 == t1_sha
            and (schemas is None or k.output_schema_sha256 == schemas[k.model][Task.T1_EXTRACTION])
            and (
                cfgs is None
                or all(
                    k.params.get(n) == v
                    for n, v in model_key_params(cfgs[k.model], Task.T1_EXTRACTION, 0)
                )
            )
            and (
                texts is None
                or k.item_id not in texts
                or k.input_sha256 == fields_sha256({"letter_text": texts[k.item_id]})
            )
        ):
            out[k.model].setdefault((k.item_id, 0), rec)
    return out


def _t4_rag_expectation(
    item_id: str,
    quote: str,
    requests: Sequence[str],
    have: Collection[str] | Mapping[str, str | None],
    need: tuple[tuple[str, str], ...],
    *,
    bundle: ContextBundle | None,
    view: str | None,
    chunk_store: ChunkStore | None,
) -> tuple[str | None, tuple[tuple[str, str], ...]]:
    """(input hash, key params) a T4 RAG record of this item must carry. With the store and the
    bundle, the rendered fields' hash and the item's own key params; otherwise no hash, and the
    bundle's T2 input hash plus the request hash as params."""
    base = have.get(item_id) if isinstance(have, Mapping) else None
    if base is None:
        raise MatrixError(
            f"{item_id}: the bundle has no input_sha256, so a T4 record cannot be tied to it; "
            "rebuild the contexts with `retrieval contexts`"
        )
    if chunk_store is not None and bundle is not None:
        try:
            item = remediation_context_item(
                bundle, quote, requests, chunk_store, index_view_version=view
            )
        except ValueError:
            pass  # a tampered or stale bundle: the executor refuses it; match on params here
        else:
            return fields_sha256(item.fields), tuple(sorted(item.key_params.items()))
    extra = [("requests_sha256", requests_sha256(requests)), ("context_input_sha256", base)]
    return None, tuple(sorted({*need, *extra}))


_TASK_OUTPUTS: Final[dict[Task, type[BaseModel]]] = {
    Task.T1_EXTRACTION: ExtractionOutput,
    Task.T2_CLASSIFICATION: ClassificationMappingOutput,
    Task.T4_REMEDIATION: RemediationOutput,
}


def output_schemas(cfgs: Mapping[str, ModelConfig]) -> dict[str, dict[Task, str]]:
    """Per model alias and task, the ``output_schema_sha256`` its records must carry."""
    return {
        alias: {task: output_schema_sha256(cfg, out) for task, out in _TASK_OUTPUTS.items()}
        for alias, cfg in cfgs.items()
    }


def plan_matrix(
    m: RunMatrix,
    letters: Sequence[str],
    cache: ResponseCache,
    *,
    model_versions: Mapping[str, str],
    bundles: Mapping[tuple[str, Condition], Collection[str] | Mapping[str, str | None]],
    golds: Sequence[GoldLetter] = (),
    prompts_dir: Path | None = None,
    texts: Mapping[str, str] | None = None,
    bundle_params: Mapping[tuple[str, Condition], Mapping[str, tuple[tuple[str, str], ...]]]
    | None = None,
    bundle_queries: Mapping[tuple[str, Condition], Mapping[str, str]] | None = None,
    chunk_store: ChunkStore | None = None,
    bundle_objects: Mapping[tuple[str, Condition], Mapping[str, ContextBundle]] | None = None,
    bundle_views: Mapping[tuple[str, Condition], Mapping[str, str]] | None = None,
    bundle_skips: Mapping[tuple[str, Condition], Mapping[str, str]] | None = None,
    schemas: Mapping[str, Mapping[Task, str]],
    cfgs: Mapping[str, ModelConfig],
) -> MatrixPlan:
    """What the matrix would run, and which cells the cache already holds.

    ``bundles`` maps (model alias, condition) to the item ids that have a context bundle
    (both ``#g`` and that model's ``#d`` ids), or to a mapping id -> the bundle's
    ``input_sha256``. A RETRIEVAL/ORACLE cell without a bundle is skipped. With ``texts`` (letter
    text) T1 cells carry the expected input hash too, so a record made from other inputs reads as
    absent (a new key, never an overwrite). A model with no entry in ``model_versions`` counts as
    ``unknown``: every cell is absent. ``cfgs`` (every matrix model) gives each cell the model
    params its record must carry (temperature, seed, max tokens), so a changed value reads as
    absent, as it is a new run key. ``schemas`` (``output_schemas(cfgs)``) makes a record of
    another output schema read as absent (required: every matrix model needs an entry).

    T4 cells reuse the T2 bundles (H3 matching). A T4 RAG cell's input hash is the rendered
    fields' when ``chunk_store`` and the bundle objects are given; otherwise it is None and the
    cell matches through params (``context_input_sha256``, ``requests_sha256``), so another
    bundle or other requests still reads as stale with no corpus text.
    """
    t1 = load_prompt(m.prompts.T1, prompts_dir)
    closed = load_prompt(m.prompts.T2_closed, prompts_dir)
    rag = load_prompt(m.prompts.T2_rag, prompts_dir)
    t4_closed = load_prompt(m.prompts.T4_closed, prompts_dir)
    t4_rag = load_prompt(m.prompts.T4_rag, prompts_dir)
    want_t2 = "T2" in m.tasks
    want_t4 = "T4" in m.tasks
    want_d = (want_t2 or want_t4) and "model" in m.t23_inputs
    versions = {a: model_versions.get(a, UNKNOWN_VERSION) for a in m.models}
    missing_schema = sorted(set(m.models) - set(schemas))
    if missing_schema:
        raise MatrixError(f"no output schemas for {missing_schema}")
    missing_cfg = sorted(set(m.models) - set(cfgs))
    if missing_cfg:
        raise MatrixError(f"no model config for {missing_cfg}")
    t1_cached = (
        t1_trial0_records(cache, m, versions, t1.sha256, texts, schemas, cfgs) if want_d else {}
    )
    cells: list[Cell] = []
    skipped: list[Skipped] = []
    pending: dict[str, list[str]] = {}

    def add(
        items: Sequence[tuple[str, str | None]],
        quotes: Mapping[str, str],
        task: Task,
        cond: Condition,
        model: str,
        inputs: Inputs,
        tpl: PromptTemplate,
        requests: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        have = bundles.get((model, cond), {}) if cond is not Condition.CLOSED_BOOK else None
        for item_id, sha in items:
            if have is not None and item_id not in have:
                why = (bundle_skips or {}).get((model, cond), {}).get(item_id)
                reason = f"no bundle: {why}" if why else NO_BUNDLE.format(matrix=m.name)
                skipped.append(Skipped(item_id, cond, model, reason))
                continue
            built_from = (bundle_queries or {}).get((model, cond), {}).get(item_id)
            if (
                have is not None
                and built_from is not None
                and item_id in quotes
                and built_from != sha256_text(build_query(quotes[item_id]))
            ):  # the bundle was built from another quote than the current one
                skipped.append(Skipped(item_id, cond, model, NO_BUNDLE_QUOTE.format(matrix=m.name)))
                continue
            if have is not None and isinstance(have, Mapping):
                sha = have[item_id]  # RAG: the bundle's hash of the rendered input
            elif have is not None:
                sha = None
            need = (bundle_params or {}).get((model, cond), {}).get(item_id, ())
            if requests is not None and have is not None:
                sha, need = _t4_rag_expectation(
                    item_id, quotes[item_id], requests[item_id], have, need,
                    bundle=(bundle_objects or {}).get((model, cond), {}).get(item_id),
                    view=(bundle_views or {}).get((model, cond), {}).get(item_id),
                    chunk_store=chunk_store,
                )  # fmt: skip
            osc = schemas[model][task]
            for trial in range(m.trials):
                params = tuple(
                    sorted(
                        {**dict(need), **dict(model_key_params(cfgs[model], task, trial))}.items()
                    )
                )
                cells.append(
                    Cell(item_id, task, cond, model, trial, inputs, versions[model],
                         tpl.sha256, sha, params, osc)
                )  # fmt: skip

    gold_in = [(i.item_id, fields_sha256(i.fields)) for i in gold_items(golds)]
    gold_quotes = {i.item_id: i.fields["deficiency_text"] for i in gold_items(golds)}
    for model in m.models:
        if "T1" in m.tasks:
            t1_in = [
                (x, None if texts is None else fields_sha256({"letter_text": texts[x]}))
                for x in sorted(letters)
            ]
            add(t1_in, {}, Task.T1_EXTRACTION, Condition.CLOSED_BOOK, model, "letter", t1)
        if not (want_t2 or want_t4):
            continue
        d_in: list[tuple[str, str | None]] = []
        d_quotes: dict[str, str] = {}
        d_requests: dict[str, list[str]] = {}
        t4_d_in: list[tuple[str, str | None]] = []
        if want_d:
            items, _, _ = model_items(sorted(letters), t1_cached[model])
            d_quotes = {i.item_id: i.fields["deficiency_text"] for i in items}
            d_in = [(i.item_id, fields_sha256(i.fields)) for i in items]
            if want_t4:
                t4_items, _, _ = model_remediation_items(sorted(letters), t1_cached[model])
                t4_d_in = [(i.item_id, fields_sha256(i.fields)) for i in t4_items]
                d_requests = {
                    i: r for i, (_, r) in model_t4_inputs(sorted(letters), t1_cached[model]).items()
                }
            pending[model] = [x for x in sorted(letters) if (x, 0) not in t1_cached[model]]
        t4_g_items = gold_remediation_items(golds) if want_t4 else []
        g_requests = {i: r for i, (_, r) in gold_t4_inputs(golds).items()} if want_t4 else {}
        t4_g_in = [(i.item_id, fields_sha256(i.fields)) for i in t4_g_items]
        for cond in m.conditions:
            if want_t4:
                t4_tpl = t4_closed if cond is Condition.CLOSED_BOOK else t4_rag
                if "gold" in m.t23_inputs:
                    add(t4_g_in, gold_quotes, Task.T4_REMEDIATION, cond, model, "g", t4_tpl,
                        g_requests)  # fmt: skip
                if want_d and cond is not Condition.ORACLE:  # C13
                    add(t4_d_in, d_quotes, Task.T4_REMEDIATION, cond, model, "d", t4_tpl,
                        d_requests)  # fmt: skip
            if not want_t2:
                continue
            tpl = closed if cond is Condition.CLOSED_BOOK else rag
            if "gold" in m.t23_inputs:
                add(gold_in, gold_quotes, Task.T2_CLASSIFICATION, cond, model, "g", tpl)
            if want_d and cond is not Condition.ORACLE:  # C13: ORACLE runs on gold only
                add(d_in, d_quotes, Task.T2_CLASSIFICATION, cond, model, "d", tpl)

    absent = {
        (r.item_id, r.task, r.condition, r.model, r.trial): r
        for r in missing_runs([c.expected() for c in cells], cache)  # one cache scan
    }
    missing: dict[Cell, Literal["absent", "error"]] = {}
    for c in cells:
        r = absent.get((c.item_id, c.task, c.condition, c.model, c.trial))
        if r is not None:
            missing[c] = r.reason
    return MatrixPlan(cells, pending, skipped, missing)


# --- the dry-run report ---------------------------------------------------------------------


def cost_upper_bound(cfg: ModelConfig, task: Task, calls: int) -> float | None:
    """USD if every call used the whole context window; None when that is unbounded and the
    model has a price. Local models cost 0.0."""
    if cfg.price_in_per_mtok is None and cfg.price_out_per_mtok is None:
        return 0.0
    out = effective_max_tokens(cfg, task)
    if cfg.context_window is None:
        return None
    return calls * compute_cost(cfg, max(cfg.context_window - out, 0), out)


def dry_run_lines(
    m: RunMatrix, plan: MatrixPlan, cfgs: Mapping[str, ModelConfig], versions: Mapping[str, str]
) -> list[str]:
    groups: dict[tuple[str, str, str], list[Cell]] = defaultdict(list)
    for c in plan.cells:
        groups[c.group].append(c)
    skipped: dict[tuple[str, str, str], int] = defaultdict(int)
    for s in plan.skipped:
        skipped[(s.condition.value, s.model, s.reason)] += 1
    out = [f"matrix {m.name} ({m.split}, trials {m.trials}); model versions:"]
    out += [f"  {a}: {versions.get(a, UNKNOWN_VERSION)}" for a in m.models]
    out.append("task  condition     model  cells cached missing max_calls max_cost_usd")
    for (task, cond, model), cs in sorted(groups.items()):
        n_missing = sum(1 for c in cs if c in plan.missing)
        absent = sum(1 for c in cs if plan.missing.get(c) == "absent")
        calls = n_missing * CALLS_PER_CELL
        bound = cost_upper_bound(cfgs[model], cs[0].task, calls)
        cost = "unbounded" if bound is None else f"{bound:.2f}"
        out.append(
            f"{task:<5} {cond:<13} {model} {len(cs)} {len(cs) - n_missing} "
            f"{n_missing} (absent {absent}, error {n_missing - absent}) {calls} {cost}"
        )
    n_d_conditions = len([c for c in m.conditions if c is not Condition.ORACLE])
    for model, ids in sorted(plan.pending_d.items()):
        if ids:
            tasks = [t for t in (Task.T2_CLASSIFICATION, Task.T4_REMEDIATION) if t.value in m.tasks]
            per_task = (
                len(ids) * ASSUMED_MAX_DEFICIENCIES * m.trials * n_d_conditions * CALLS_PER_CELL
            )
            calls = per_task * len(tasks)
            bounds = [cost_upper_bound(cfgs[model], t, per_task) for t in tasks]
            unbounded = any(b is None for b in bounds)
            cost = "unbounded" if unbounded else f"{sum(b or 0.0 for b in bounds):.2f}"
            names = "+".join(t.value for t in tasks)
            out.append(f"pending #d: {model}: {len(ids)} letters have no T1 trial 0 yet: {ids}")
            out.append(
                f"  pending #d {names} upper bound: {calls} calls, {cost} USD (assumes at most "
                f"{ASSUMED_MAX_DEFICIENCIES} deficiencies per letter; not measured)"
            )
    if "T4" in m.tasks and "T1" not in m.tasks and "model" in m.t23_inputs:
        waiting = sorted({x for ids in plan.pending_d.values() for x in ids})
        if waiting:
            out.append(
                f"T4 #d cells await T1 trial 0 for {len(waiting)} letters: run "
                f"`crl-bench run --matrix {m.name.removesuffix('-t4')}` first"
            )
    for (cond, model, why), n in sorted(skipped.items()):
        out.append(f"skipped {n} items: {cond} {model}: {why}")
    return out


def dry_run(
    m: RunMatrix,
    cfgs: Mapping[str, ModelConfig],
    store: RunStore,
    *,
    manifest_dir: Path,
    gold_dir: Path,
    export: str = DEFAULT_EXPORT,
    tag_exists: Callable[[str], bool],
    model_version: str | None = None,
    prompts_dir: Path | None = None,
    contexts_loader: Callable[[], LoadedContexts] | None = None,
    texts_of: Callable[[Sequence[str]], Mapping[str, str] | None] | None = None,
) -> list[str]:
    """The plan's report lines. No network, no provider: the model version is ``model_version``,
    else the one the cache holds for the alias, else ``unknown`` (every cell absent).
    ``contexts_loader`` is called after the letters are resolved (the C2 gate); a
    RETRIEVAL/ORACLE cell without a usable frozen bundle shows as skipped."""
    from crl_bench.runs.contexts import plan_bundle_args

    resolved = resolve_letters(
        m, manifest_dir=manifest_dir, gold_dir=gold_dir, export=export, tag_exists=tag_exists
    )
    t1 = load_prompt(m.prompts.T1, prompts_dir)
    versions: dict[str, str] = {}
    for alias in m.models:
        try:
            versions[alias] = model_version or discover_model_version(
                store.cache, alias, t1, resolved.letter_ids
            )
        except NoCachedVersionError:
            versions[alias] = UNKNOWN_VERSION
    texts = texts_of(resolved.letter_ids) if texts_of is not None else None
    plan = plan_matrix(
        m,
        resolved.letter_ids,
        store.cache,
        model_versions=versions,
        golds=resolved.golds,
        prompts_dir=prompts_dir,
        texts=texts,
        schemas=output_schemas(cfgs),
        cfgs=cfgs,
        **(
            plan_bundle_args(contexts_loader(), versions, t1.sha256)
            if contexts_loader is not None
            else {"bundles": {}}
        ),
    )
    lines = dry_run_lines(m, plan, cfgs, versions)
    if "T1" in m.tasks and texts is None:
        lines.insert(
            1 + len(m.models),  # after the model versions block
            "T1 inputs unchecked: no letter text here; T1 cells match on item, version and "
            "prompt only",
        )
    return lines
