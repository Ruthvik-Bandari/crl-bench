"""Demo: one letter's cached pipeline outputs (T1 -> T2/T3 -> T4) assembled for display.

Replay only: this reads the run cache and the committed manifests (and, when present, the local
letter text and corpus chunk text). It never calls a model, a retriever or the network.

Blindness guard (C2): a letter outside the dev split is refused unless the frozen gold tag exists,
the same check the runner applies to a test matrix. Before the freeze only dev letters show.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from crl_bench.annotation.split import load_split
from crl_bench.annotation.tasks import CanonicalLetter, TaskExportError, load_canonical
from crl_bench.corpus.build import CorpusBuildError, corpus_paths
from crl_bench.evaluation.quotes import match_quote
from crl_bench.evaluation.retrieval_eval import (
    DEFAULT_EXPORT,
    RetrievalEvalError,
    guard_dev_letters,
)
from crl_bench.pilot import NoCachedVersionError, discover_model_version
from crl_bench.prompts import load_prompt
from crl_bench.providers.config import load_models
from crl_bench.retrieval.base import ChunkStore, RetrievalError
from crl_bench.runs.cache import ResponseCache
from crl_bench.runs.contexts import load_contexts
from crl_bench.runs.execute import plan_from_cache
from crl_bench.runs.matrix import Cell, git_tag_exists, load_matrix
from crl_bench.runs.runner import model_item_id, parse_t1
from crl_bench.runs.store import RunStore
from crl_bench.schemas import (
    ClassificationMappingOutput,
    Condition,
    CorpusDoc,
    RemediationOutput,
    RunRecord,
    Task,
)

DEFAULT_MATRICES = ("smoke-dev", "smoke-dev-t4")
GOLD_TAG = "gold-v1"


class DemoError(ValueError):
    """The demo cannot show this letter."""


class DemoRefusedError(DemoError):
    """The blindness guard refused the letter (API: 403)."""


class DemoNotFoundError(DemoError):
    """Nothing cached to show (API: 404)."""


@dataclass(frozen=True)
class DemoSettings:
    runs_dir: Path = Path("runs")
    matrix_path: Path = Path("configs/runs.yaml")
    models_path: Path = Path("configs/models.yaml")
    manifest_dir: Path = Path("data/manifests")
    interim_dir: Path = Path("data/interim")
    corpus_dir: Path = Path("data/corpus")
    contexts_dir: Path = Path("data/contexts")
    export: str = DEFAULT_EXPORT
    matrices: tuple[str, ...] = DEFAULT_MATRICES
    model_version: str | None = None  # default: discovered from the cache
    model: str | None = None  # default: the first model of each matrix
    condition: Condition = Condition.RETRIEVAL
    trial: int = 0
    tag_exists: Callable[[str], bool] = git_tag_exists


class _View(BaseModel):
    model_config = ConfigDict(frozen=True)


class Citation(_View):
    id: str
    doc_id: str
    section: str | None
    title: str | None  # None: the document is not in the corpus manifest
    kind: str | None
    source_id: str | None
    text: str | None  # None: chunk text not available locally


class Reference(_View):
    reference: str
    citations: list[Citation]


class Classification(_View):
    primary_category: str
    secondary_category: str | None
    confidence: float
    abstain_reason: str | None
    references: list[Reference]


class Action(_View):
    action: str
    basis: str
    addresses: list[str]  # the FDA requests (text) the action covers
    citations: list[Citation]


class Plan(_View):
    status: str
    abstain_reason: str | None
    actions: list[Action]
    assumptions: list[str]
    missing_information: list[str]


class Location(_View):
    start: int | None
    end: int | None
    page: int | None
    match_tier: str  # quote matcher tier: 1/2/2h verbatim, 3 fragments, 0 not found


class DeficiencyView(_View):
    index: int
    item_id: str
    quote: str
    summary: str
    fda_requests: list[str]
    location: Location | None  # None: letter text not available locally
    classification: Classification | None
    plan: Plan | None


class DemoReport(_View):
    letter_id: str
    matrices: list[str]
    model: str | None
    model_version: str | None
    condition: str
    trial: int
    abstain_reason: str | None
    deficiencies: list[DeficiencyView]
    notes: list[str]


# --- the guard ------------------------------------------------------------------------------


def require_visible(letter_id: str, s: DemoSettings) -> None:
    """Dev letters always; any other letter only once the frozen gold tag exists (C2)."""
    ids = load_split(s.manifest_dir, s.export)["letter_ids"]
    if letter_id in {str(i) for i in ids["dev"]}:
        try:
            guard_dev_letters([letter_id], s.manifest_dir, s.export, purpose="demo")
        except RetrievalEvalError as exc:
            raise DemoRefusedError(str(exc)) from exc
        return
    if not s.tag_exists(GOLD_TAG):
        raise DemoRefusedError(
            f"{letter_id}: refused, not in the dev split and git tag {GOLD_TAG} does not exist (C2)"
        )
    if letter_id not in {str(i) for i in ids["test"]}:
        raise DemoNotFoundError(f"{letter_id}: not a letter of the split")


def _aliases(s: DemoSettings) -> list[str]:
    if s.model:
        return [s.model]
    return sorted({load_matrix(s.matrix_path, n)[0].models[0] for n in s.matrices})


def list_letters(s: DemoSettings) -> list[str]:
    """Dev letters with a cached ``ok`` T1 record for the demo's model(s)."""
    dev = {str(i) for i in load_split(s.manifest_dir, s.export)["letter_ids"]["dev"]}
    aliases = set(_aliases(s))
    found = {
        r.key.item_id
        for r in RunStore(s.runs_dir).cache.iter_records()
        if r.key.task is Task.T1_EXTRACTION and r.status == "ok" and r.key.model in aliases
    }
    return sorted(dev & found)


# --- corpus resolution ----------------------------------------------------------------------


class Resolver:
    """Chunk id -> document and (when the local store exists) text. One load per corpus version."""

    def __init__(self, s: DemoSettings) -> None:
        self._s = s
        self._docs: dict[str, dict[str, CorpusDoc]] = {}
        self._stores: dict[str, ChunkStore | None] = {}

    def _load(self, version: str) -> None:
        if version in self._docs:
            return
        s = self._s
        docs: dict[str, CorpusDoc] = {}
        try:
            lines = corpus_paths(s.manifest_dir, version)[0].read_text("utf-8").splitlines()
            docs = {d.doc_id: d for d in (CorpusDoc.model_validate_json(x) for x in lines if x)}
        except (OSError, ValidationError):
            pass
        store: ChunkStore | None
        try:
            store = ChunkStore.load(s.corpus_dir, s.manifest_dir, version)
        except (CorpusBuildError, RetrievalError, OSError, ValueError):
            store = None
        self._docs[version], self._stores[version] = docs, store

    def citation(self, chunk_id: str, version: str) -> Citation:
        self._load(version)
        doc_id, _, rest = chunk_id.partition("#")
        doc = self._docs[version].get(doc_id)
        store = self._stores[version]
        row = None if store is None else store.position.get(chunk_id)
        return Citation(
            id=chunk_id,
            doc_id=doc_id,
            section=rest.rpartition("#")[0] or rest or None,
            title=doc.title if doc else None,
            kind=doc.kind if doc else None,
            source_id=doc.source_id if doc else None,
            text=None if store is None or row is None else store.texts[row],
        )


# --- assembly -------------------------------------------------------------------------------

_Slot = tuple[str, Task, Condition, str, int]


def _index(cache: ResponseCache, letter_id: str) -> dict[_Slot, list[RunRecord]]:
    out: dict[_Slot, list[RunRecord]] = {}
    for r in cache.iter_records():
        k = r.key
        if k.item_id == letter_id or k.item_id.startswith(letter_id + "#"):
            out.setdefault((k.item_id, k.task, k.condition, k.model, k.trial_id), []).append(r)
    return out


def _pick(index: Mapping[_Slot, list[RunRecord]], c: Cell) -> RunRecord | None:
    """The cached record the cell expects (the plan's own match rule), smallest cache key."""
    hits = [
        r
        for r in index.get((c.item_id, c.task, c.condition, c.model, c.trial), [])
        if r.status != "error"
        and r.key.model_version == c.model_version
        and r.key.prompt_sha256 == c.prompt_sha256
        and (c.input_sha256 is None or r.key.input_sha256 == c.input_sha256)
        and (c.output_schema_sha256 is None or r.key.output_schema_sha256 == c.output_schema_sha256)
        and all(r.key.params.get(k) == v for k, v in c.params)
    ]
    return min(hits, key=lambda r: r.cache_key) if hits else None


def _canonical(s: DemoSettings, letter_id: str) -> CanonicalLetter | None:
    try:
        return load_canonical(s.manifest_dir, s.interim_dir, s.export, {letter_id}).get(letter_id)
    except (OSError, TaskExportError, ValueError):
        return None


def _locate(quote: str, canon: CanonicalLetter | None) -> Location | None:
    if canon is None:
        return None
    m = match_quote(quote, canon.letter.text)
    page = None
    if m.start is not None:
        page = next(
            (p.page_no for p in canon.letter.page_spans if p.span.start <= m.start < p.span.end),
            None,
        )
    return Location(start=m.start, end=m.end, page=page, match_tier=m.tier)


def assemble(letter_id: str, s: DemoSettings, resolver: Resolver | None = None) -> DemoReport:
    """The report of one letter from the cache. Raises ``DemoRefusedError`` (blindness guard) or
    ``DemoNotFoundError`` (no usable T1 record for the model and matrices)."""
    require_visible(letter_id, s)
    resolver = resolver or Resolver(s)
    cfgs = load_models(s.models_path)
    store = RunStore(s.runs_dir)
    index = _index(store.cache, letter_id)
    canon = _canonical(s, letter_id)
    texts = {letter_id: canon.letter.text} if canon else None
    notes: list[str] = []
    t1: RunRecord | None = None
    by_task: dict[Task, dict[str, RunRecord]] = {
        Task.T2_CLASSIFICATION: {},
        Task.T4_REMEDIATION: {},
    }
    model = version = corpus = None
    for name in s.matrices:
        m, _ = load_matrix(s.matrix_path, name)
        if m.split == "test" and not s.tag_exists(GOLD_TAG):
            raise DemoRefusedError(
                f"matrix {name}: refused, test split and git tag {GOLD_TAG} is absent"
            )
        alias = s.model or m.models[0]
        if alias not in cfgs:
            raise DemoError(f"unknown model alias {alias!r} (see {s.models_path})")
        m = m.model_copy(update={"models": [alias]})
        try:
            ver = s.model_version or discover_model_version(
                store.cache, alias, load_prompt(m.prompts.T1), [letter_id]
            )
        except NoCachedVersionError:
            notes.append(f"{name}: no cached T1 record for {alias}")
            continue
        contexts = load_contexts(m, manifest_dir=s.manifest_dir, contexts_root=s.contexts_dir)
        plan = plan_from_cache(
            m, [letter_id], store, {alias: ver}, contexts, texts=texts, cfgs=cfgs
        )
        model, version, corpus = alias, ver, str(m.corpus or "v1")
        for task in (Task.T1_EXTRACTION, Task.T2_CLASSIFICATION, Task.T4_REMEDIATION):
            want_cond = Condition.CLOSED_BOOK if task is Task.T1_EXTRACTION else s.condition
            want_trial = 0 if task is Task.T1_EXTRACTION else s.trial  # #d items come from trial 0
            cells = [
                c for c in plan.cells
                if c.task is task and c.condition is want_cond and c.trial == want_trial
                and c.inputs != "g"
            ]  # fmt: skip
            if not cells:
                if task.value in m.tasks:
                    notes.append(f"{name}: no {task.value} cells for {want_cond.value}")
                continue
            for c in cells:
                rec = _pick(index, c)
                if rec is None:
                    notes.append(
                        f"{name}: {c.item_id} {task.value} not cached ({plan.missing.get(c)})"
                    )
                elif task is Task.T1_EXTRACTION:
                    t1 = rec
                else:
                    by_task[task][c.item_id] = rec
    if t1 is None:
        raise DemoNotFoundError(
            f"{letter_id}: no cached T1 record for the chosen model and matrices"
        )
    try:
        out = parse_t1(t1)
    except ValidationError:
        out = None
    if out is None:
        raise DemoNotFoundError(f"{letter_id}: the cached T1 record is not a usable extraction")

    def cites(ids: list[str]) -> list[Citation]:
        return [resolver.citation(i, corpus or "v1") for i in ids]

    rows: list[DeficiencyView] = []
    for idx, d in enumerate(out.deficiencies, 1):
        item = model_item_id(letter_id, idx)
        cls = _parse(ClassificationMappingOutput, by_task[Task.T2_CLASSIFICATION].get(item), notes)
        rem = _parse(RemediationOutput, by_task[Task.T4_REMEDIATION].get(item), notes)
        rows.append(
            DeficiencyView(
                index=idx, item_id=item, quote=d.quote, summary=d.summary,
                fda_requests=list(d.fda_requests), location=_locate(d.quote, canon),
                classification=None if cls is None else Classification(
                    primary_category=cls.primary_category.value,
                    secondary_category=cls.secondary_category and cls.secondary_category.value,
                    confidence=cls.confidence, abstain_reason=cls.abstain_reason,
                    references=[Reference(reference=r.reference, citations=cites(r.citation_ids))
                                for r in cls.references],
                ),
                plan=None if rem is None else Plan(
                    status=rem.status.value, abstain_reason=rem.abstain_reason,
                    assumptions=list(rem.assumptions),
                    missing_information=list(rem.missing_information),
                    actions=[
                        Action(
                            action=a.action, basis=a.basis.value, citations=cites(a.citation_ids),
                            addresses=[d.fda_requests[i] for i in a.addresses_requests
                                       if i < len(d.fda_requests)],
                        )
                        for a in rem.actions
                    ],
                ),
            )
        )  # fmt: skip
    if canon is None:
        notes.append("letter text not available locally: no page or offset shown")
    return DemoReport(
        letter_id=letter_id, matrices=list(s.matrices), model=model, model_version=version,
        condition=s.condition.value, trial=s.trial, abstain_reason=out.abstain_reason,
        deficiencies=rows, notes=notes,
    )  # fmt: skip


def _parse[T: BaseModel](model: type[T], rec: RunRecord | None, notes: list[str]) -> T | None:
    if rec is None:
        return None
    if rec.status != "ok" or rec.raw_response is None:
        notes.append(f"{rec.key.item_id} {rec.key.task.value}: record status {rec.status}")
        return None
    try:
        return model.model_validate_json(rec.raw_response)
    except ValidationError:
        notes.append(f"{rec.key.item_id} {rec.key.task.value}: record does not validate")
        return None
