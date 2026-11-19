"""`crl-bench retrieval eval`: recall and MRR of the retrievers against DEV gold (the M1 gate).

Dev only, by construction. There is no split parameter anywhere in this module: gold comes from
``load_gold(version, "dev")`` or from a dev annotation file, and every letter (gold or pilot
selection) must be in the split manifest's dev list and absent from the gold sample, or the
module refuses with the letters named, before any corpus or index is opened. Test gold is never
imported or loaded here.

A gold passage follows Decision 8: a chunk of a document whose target matches a gold target under
``score.targets_match`` (a gold part accepts any section, ICH matches at code level when either
side lacks the revision, guidance needs the exact document); statutes are not in the corpus and
are ignored; an ambiguous reference is one group (any of its targets). Only chunks eligible on the
letter date count (point-in-time pre-filter), and a query needs at least one. Reports hold ids
and aggregates only, never text, and carry no timestamps.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from crl_bench.annotation.freeze import frozen_meta, labels_line, load_gold
from crl_bench.annotation.sample import sample_path
from crl_bench.annotation.silver import AI_DISCLOSURE, LABELS_LINE_AI
from crl_bench.annotation.split import load_split
from crl_bench.corpus.build import corpus_paths
from crl_bench.evaluation.agreement import BootstrapCI, cluster_bootstrap, fmt_ci
from crl_bench.evaluation.score import ICH_TARGET, counted_gold_references, split_cfr
from crl_bench.retrieval.base import ChunkStore, Encoder, RetrievalError, Retriever
from crl_bench.retrieval.bm25 import BM25Retriever
from crl_bench.retrieval.context import (
    build_query,
    chunks_of_target,
    config_sha256,
    is_searchable,
)
from crl_bench.retrieval.dense import (
    DenseUnavailableError,
    SentenceTransformerEncoder,
    index_dir,
    index_meta_path,
    load_dense_index,
)
from crl_bench.retrieval.hybrid import HybridRetriever
from crl_bench.runs.runner import gold_item_id
from crl_bench.schemas import (
    Category,
    CharSpan,
    CorpusMeta,
    DenseIndexMeta,
    GoldDeficiency,
    GoldLetter,
    GoldReference,
    LetterRecord,
    RetrievalConfig,
)

DEFAULT_EXPORT: Final = "2026-10-05"
KS: Final = (1, 3, 8, 20)
BANNER: Final = "DEV — not a headline result"
_COUNTED: Final = ("resolved", "ambiguous")
_RETRIEVER_ORDER: Final = ("bm25", "dense", "hybrid")


class RetrievalEvalError(ValueError):
    """The evaluation refuses: wrong split, bad gold source, or inconsistent inputs."""


@dataclass(frozen=True)
class LetterMeta:
    on: date
    family_id: str


# --- dev-only loading --------------------------------------------------------------------------


def _read_ids(path: Path, key: str) -> list[str]:
    try:
        data = json.loads(path.read_text("utf-8"))
        ids = data["letter_ids"] if key == "" else data["letter_ids"][key]
        return [str(x) for x in ids]
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise RetrievalEvalError(f"{path.name}: unreadable manifest ({exc})") from exc


def guard_dev_letters(
    letter_ids: Iterable[str],
    manifest_dir: Path,
    export: str = DEFAULT_EXPORT,
    *,
    purpose: str = "retrieval eval",
) -> None:
    """Refuse any letter that is not in the split's dev list or that is in the gold sample.
    ``purpose`` only words the message (``"run"``, ``"retrieval eval"``)."""
    dev = set(load_split(manifest_dir, export)["letter_ids"]["dev"])
    sample_file = sample_path(manifest_dir, export)
    sample = set(_read_ids(sample_file, "")) if sample_file.is_file() else set()
    ids = set(letter_ids)
    outside = sorted(ids - dev)
    in_sample = sorted(ids & sample)
    if outside or in_sample:
        parts = []
        if outside:
            parts.append(f"not in the dev split: {outside}")
        if in_sample:
            parts.append(f"in the gold sample: {in_sample}")
        raise RetrievalEvalError(f"{purpose} is dev only; refusing letters " + "; ".join(parts))


def load_dev_gold(
    *,
    gold_version: str | None,
    dev_gold_path: Path | None,
    manifest_dir: Path,
    export: str = DEFAULT_EXPORT,
    gold_dir: Path = Path("data/gold"),
    purpose: str = "retrieval eval",
) -> list[GoldLetter]:
    """Dev gold from exactly one source, with every letter checked against the dev split.

    ``load_gold(version, "dev")`` (frozen) or an ``annotate import`` output (unfrozen dev
    annotation is fine for M1: dev gold needs no adjudication, D-016 item 5).
    """
    if (gold_version is None) == (dev_gold_path is None):
        raise RetrievalEvalError("give exactly one of a frozen gold version or a dev gold file")
    if dev_gold_path is not None:
        golds = _read_gold_file(dev_gold_path)
    else:
        golds = load_gold(str(gold_version), "dev", gold_dir=gold_dir, manifest_dir=manifest_dir)
    guard_dev_letters((g.letter_id for g in golds), manifest_dir, export, purpose=purpose)
    return golds


def gold_source_label(
    golds: Sequence[GoldLetter], *, gold: str | None, dev_gold: Path | None, gold_dir: Path
) -> str:
    """The report's gold line: the source, and what the labels are (a frozen version says so in
    its meta). The AI-only line always carries the disclosure. Refuses a human/AI mix."""
    source = (
        f"dev gold version {gold}"
        if gold
        else f"dev gold file {dev_gold.name if dev_gold else '?'}"
    )
    line = labels_line(golds, frozen_meta(gold, gold_dir) if gold else None)
    return f"{source}; {line}" + (f". {AI_DISCLOSURE}" if LABELS_LINE_AI in line else "")


def _read_gold_file(path: Path) -> list[GoldLetter]:
    if not path.is_file():
        raise RetrievalEvalError(f"{path} does not exist")
    out: list[GoldLetter] = []
    for n, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            out.append(GoldLetter.model_validate_json(line))
        except ValidationError as exc:
            raise RetrievalEvalError(f"{path.name} line {n}: not a valid GoldLetter") from exc
    dup = sorted(i for i, c in Counter(g.letter_id for g in out).items() if c > 1)
    if dup:
        raise RetrievalEvalError(f"{path.name}: duplicate letters {dup}")
    return out


def load_letter_meta(manifest_dir: Path, export: str = DEFAULT_EXPORT) -> dict[str, LetterMeta]:
    """letter_id -> (letter date, family) from the committed letters manifest (dated only)."""
    out: dict[str, LetterMeta] = {}
    path = manifest_dir / f"openfda-crl-{export}.jsonl"
    for line in path.read_text("utf-8").splitlines():
        rec = LetterRecord.model_validate_json(line)
        if rec.letter_date is not None:
            out[rec.letter_id] = LetterMeta(rec.letter_date, rec.family_id)
    return out


def pilot_letters(manifest_dir: Path, export: str = DEFAULT_EXPORT) -> list[str]:
    return sorted(_read_ids(manifest_dir / f"pilot-selection-{export}.json", ""))


# --- queries -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalRef:
    """One resolved or ambiguous gold reference, as eligible chunks on the letter date."""

    source: str  # named_in_letter | annotator_chosen
    kind: str  # cfr | ich | fda_guidance
    targets: tuple[str, ...]
    chunks: frozenset[str]  # eligible (point-in-time) gold chunks
    strict_chunks: frozenset[str]  # the subset that survives strict guidance filtering
    in_corpus: bool  # some document of the corpus matches, eligible or not


@dataclass(frozen=True)
class Unavailable:
    target: str  # the reference's targets joined by " | "
    kind: str
    in_corpus: bool  # False: no document at all; True: only ineligible versions


@dataclass(frozen=True)
class EvalQuery:
    item_id: str
    letter_id: str
    family_id: str
    on: date
    query_sha256: str
    gold_targets: frozenset[str]
    eligible_gold_chunks: frozenset[str]
    query: str = field(repr=False)  # never written to a report
    refs: tuple[EvalRef, ...] = ()
    unavailable: tuple[Unavailable, ...] = ()
    strict_gold_chunks: frozenset[str] = frozenset()
    unsearchable: bool = False  # nothing searchable left in the query: never scored as a hit

    @property
    def eligible(self) -> bool:
        return bool(self.eligible_gold_chunks) and not self.unsearchable


@dataclass(frozen=True)
class M1Miss:
    letter_id: str
    reason: str


def target_kind(target: str) -> str:
    if split_cfr(target) is not None:
        return "cfr"
    return "ich" if ICH_TARGET.match(target) else "fda_guidance"


def _ref_kind(targets: Sequence[str]) -> str:
    """The kind of a reference's targets; an ambiguous reference spanning kinds is ``mixed``."""
    kinds = {target_kind(t) for t in targets}
    return kinds.pop() if len(kinds) == 1 else "mixed"


def eval_queries(
    golds: Sequence[GoldLetter],
    corpus: ChunkStore,
    cfg: RetrievalConfig,
    *,
    letters: Sequence[str] | None,
    meta: Mapping[str, LetterMeta],
    item_tag: str = "g",
) -> list[EvalQuery]:
    """One query per readable gold deficiency that has a resolved or ambiguous corpus reference.

    ``eligible`` says whether some gold chunk exists on the letter date. Ordered by letter id,
    then deficiency index. Item ids: gold ``<letter>#g<i>`` (``runner.gold_item_id``, ``i`` is
    1-based), silver ``<letter>#s<i>`` (``item_tag="s"``).
    """
    if corpus.pit != cfg.pit:
        raise RetrievalEvalError("the chunk store's PIT settings differ from the config's")
    wanted = None if letters is None else set(letters)
    by_target: dict[str, frozenset[str]] = {}
    by_date: dict[date, tuple[frozenset[str], frozenset[str]]] = {}

    def of_target(t: str) -> frozenset[str]:
        if t not in by_target:
            by_target[t] = chunks_of_target(corpus, t)
        return by_target[t]

    def on_date(on: date) -> tuple[frozenset[str], frozenset[str]]:
        if on not in by_date:
            cand = corpus.candidates(on)
            strict = corpus.eligible(on, True)
            by_date[on] = (
                frozenset(corpus.chunk_ids[int(i)] for i in cand),
                frozenset(corpus.chunk_ids[int(i)] for i in cand if strict[int(i)]),
            )
        return by_date[on]

    out: list[EvalQuery] = []
    for gold in sorted(golds, key=lambda g: g.letter_id):
        if wanted is not None and gold.letter_id not in wanted:
            continue
        info = meta.get(gold.letter_id)
        if info is None:
            raise RetrievalEvalError(f"{gold.letter_id}: no letter date and family in the manifest")
        cand, strict = on_date(info.on)
        for idx, d in enumerate(gold.deficiencies):
            if d.unreadable:
                continue
            refs: list[EvalRef] = []
            unavailable: list[Unavailable] = []
            for r, targets in counted_gold_references(d):
                every = frozenset().union(*(of_target(t) for t in targets))
                chunks = every & cand
                kind = _ref_kind(targets)
                refs.append(
                    EvalRef(r.source, kind, tuple(targets), chunks, chunks & strict, bool(every))
                )
                if not chunks:
                    unavailable.append(Unavailable(" | ".join(targets), kind, bool(every)))
            if not refs:
                continue
            query = build_query(d.quote)
            out.append(
                EvalQuery(
                    item_id=(
                        gold_item_id(gold.letter_id, idx + 1)
                        if item_tag == "g"
                        else f"{gold.letter_id}#{item_tag}{idx + 1}"
                    ),
                    letter_id=gold.letter_id,
                    family_id=info.family_id,
                    on=info.on,
                    query_sha256=hashlib.sha256(query.encode("utf-8")).hexdigest(),
                    gold_targets=frozenset(t for r in refs for t in r.targets),
                    eligible_gold_chunks=frozenset().union(*(r.chunks for r in refs)),
                    query=query,
                    refs=tuple(refs),
                    unavailable=tuple(unavailable),
                    strict_gold_chunks=frozenset().union(*(r.strict_chunks for r in refs)),
                    unsearchable=not is_searchable(query),
                )
            )
    return out


def silver_queries(
    letter_ids: Sequence[str],
    corpus: ChunkStore,
    cfg: RetrievalConfig,
    *,
    manifest_dir: Path,
    interim_dir: Path,
    meta: Mapping[str, LetterMeta],
    export: str = DEFAULT_EXPORT,
) -> list[EvalQuery]:
    """SILVER diagnostic queries: the pre-segmenter's regions of dev letters, each with the
    letter-cited references the resolver found inside it. NOT gold and never M1: the region
    usually contains the literal citation. Item ids are ``<letter>#s<region>``."""
    from crl_bench.annotation.presegment import presegment
    from crl_bench.annotation.tasks import load_canonical, load_silver_refs

    guard_dev_letters(letter_ids, manifest_dir, export)
    canon = load_canonical(manifest_dir, interim_dir, export, set(letter_ids))
    silver = load_silver_refs(manifest_dir, export)
    golds: list[GoldLetter] = []
    for lid in sorted(canon):
        text = canon[lid].letter.text
        defs: list[GoldDeficiency] = []
        for p in presegment(text):
            refs = [
                GoldReference(
                    text=" ".join(r.ref.raw.split()),
                    source="named_in_letter",
                    origin="prediction_accepted",
                    status=r.status,
                    targets=list(r.targets),
                )
                for r in sorted(silver.get(lid, []), key=lambda r: r.ref.span.start)
                if p.start <= r.ref.span.start
                and r.ref.span.end <= p.end
                and r.status.value in _COUNTED
            ]
            defs.append(
                GoldDeficiency(
                    span=CharSpan(start=p.start, end=p.end),
                    quote=text[p.start : p.end],
                    primary_category=Category.OTHER,
                    references=refs[:3],
                )
            )
        golds.append(
            GoldLetter(
                letter_id=lid,
                text_sha256=canon[lid].letter.text_sha256,
                annotator="A1",
                deficiencies=defs,
            )
        )
    return eval_queries(golds, corpus, cfg, letters=letter_ids, meta=meta, item_tag="s")


def m1_queries(
    queries: Sequence[EvalQuery],
    pilot: Sequence[str],
    seed: int,
    *,
    gold_letter_ids: Collection[str] | None = None,
) -> list[EvalQuery | M1Miss]:
    """Decision 9: per pilot letter, a seeded pick among its deficiencies that have a gold chunk
    eligible on the letter date. A letter with none is a miss with its reason, never substituted.
    Ordered by letter id."""
    by_letter: dict[str, list[EvalQuery]] = defaultdict(list)
    for q in queries:
        by_letter[q.letter_id].append(q)
    out: list[EvalQuery | M1Miss] = []
    for lid in sorted(set(pilot)):
        mine = by_letter.get(lid, [])
        ok = [q for q in mine if q.eligible]
        if ok:
            out.append(
                min(ok, key=lambda q: hashlib.sha256(f"{seed}:{q.item_id}".encode()).hexdigest())
            )
        elif gold_letter_ids is not None and lid not in gold_letter_ids:
            out.append(M1Miss(lid, "no dev gold for this letter"))
        elif not mine:
            out.append(
                M1Miss(
                    lid, "no readable dev-gold deficiency with a resolved or ambiguous reference"
                )
            )
        else:
            blank = sum(q.unsearchable for q in mine)
            out.append(
                M1Miss(
                    lid,
                    f"none eligible: {len(mine)} deficiencies with gold targets, none has a chunk "
                    "in the corpus eligible at the letter date"
                    + (f" ({blank} with no searchable query text)" if blank else ""),
                )
            )
    return out


# --- scoring -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Metric:
    value: float | None
    ci: BootstrapCI


@dataclass(frozen=True)
class Block:
    n: int
    n_families: int
    recall: dict[int, Metric]
    mrr: Metric


@dataclass(frozen=True)
class QueryRank:
    item_id: str
    letter_id: str
    family_id: str
    first_rank: int | None  # rank of the first gold chunk within the top max(ks), else None
    strict_rank: int | None = None


@dataclass(frozen=True)
class RetrievalScores:
    ks: tuple[int, ...]
    overall: Block
    by_source: dict[str, Block]
    by_kind: dict[str, Block]
    ranks: tuple[QueryRank, ...]
    strict: Block | None  # the strict-PIT sensitivity row (R2); None when not requested


Row = tuple[str, int | None]  # (family, first gold rank)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _block(rows: Sequence[Row], ks: Sequence[int]) -> Block:
    clusters: dict[str, list[int | None]] = defaultdict(list)
    for fam, rank in rows:
        clusters[fam].append(rank)
    top = max(ks)

    def recall_stat(k: int) -> Callable[[list[int | None]], float | None]:
        return lambda rs: _mean([1.0 if r is not None and r <= k else 0.0 for r in rs])

    def mrr_stat(rs: list[int | None]) -> float | None:
        return _mean([1.0 / r if r is not None and r <= top else 0.0 for r in rs])

    ranks = [r for _, r in rows]

    def metric(stat: Callable[[list[int | None]], float | None]) -> Metric:
        return Metric(stat(ranks), cluster_bootstrap(clusters, stat))

    return Block(
        n=len(rows),
        n_families=len(clusters),
        recall={k: metric(recall_stat(k)) for k in ks},
        mrr=metric(mrr_stat),
    )


def _first(ids: Sequence[str], gold: frozenset[str]) -> int | None:
    return next((i for i, c in enumerate(ids, start=1) if c in gold), None)


def evaluate(
    queries: Sequence[EvalQuery],
    retriever: Retriever,
    ks: Sequence[int] = KS,
    *,
    strict: Callable[[date], frozenset[str]] | None = None,
) -> RetrievalScores:
    """Per-query first gold rank over the eligible queries; recall@k is the share of queries with
    a gold chunk in the top k; MRR@max(ks). CIs are family-cluster bootstraps. ``by_source`` and
    ``by_kind`` score each query against only the gold references of that source or kind.
    ``strict`` (date -> allowed chunk ids) adds the strict-PIT row: retrieval restricted to those
    chunks, gold restricted to its strict-eligible chunks, queries left without any dropped."""
    ks = tuple(ks)
    top = max(ks)
    rows: list[Row] = []
    ranks: list[QueryRank] = []
    by_source: dict[str, list[Row]] = defaultdict(list)
    by_kind: dict[str, list[Row]] = defaultdict(list)
    strict_rows: list[Row] = []
    for q in queries:
        if not q.eligible:
            continue
        ids = [h.chunk_id for h in retriever.search(q.query, on=q.on, k=top)]
        first = _first(ids, q.eligible_gold_chunks)
        rows.append((q.family_id, first))
        for group, attr in ((by_source, "source"), (by_kind, "kind")):
            for name in sorted({getattr(r, attr) for r in q.refs}):
                gold = frozenset().union(*(r.chunks for r in q.refs if getattr(r, attr) == name))
                if gold:
                    group[name].append((q.family_id, _first(ids, gold)))
        s_rank = None
        if strict is not None and q.strict_gold_chunks:
            hits = retriever.search(q.query, on=q.on, k=top, restrict_to=strict(q.on))
            s_rank = _first([h.chunk_id for h in hits], q.strict_gold_chunks)
            strict_rows.append((q.family_id, s_rank))
        ranks.append(QueryRank(q.item_id, q.letter_id, q.family_id, first, s_rank))
    return RetrievalScores(
        ks=ks,
        overall=_block(rows, ks),
        by_source={n: _block(r, ks) for n, r in sorted(by_source.items())},
        by_kind={n: _block(r, ks) for n, r in sorted(by_kind.items())},
        ranks=tuple(ranks),
        strict=_block(strict_rows, ks) if strict is not None else None,
    )


# --- the gate ----------------------------------------------------------------------------------


def gate(hits: int, n: int, threshold: int, k: int = 8) -> str:
    verdict = "PASS" if hits >= threshold else "FAIL"
    return f"M1 retrieval: {verdict} ({hits}/{n} at k={k}, threshold {threshold})"


@dataclass(frozen=True)
class M1Result:
    retriever: str
    queries: Sequence[EvalQuery | M1Miss]
    ranks: Mapping[str, int | None]  # item id -> first gold rank (top 20)
    k: int
    threshold: int
    gold_letters: int | None = None  # pilot letters that have dev gold (None: not partial)

    @property
    def hits(self) -> int:
        return sum(
            1
            for q in self.queries
            if isinstance(q, EvalQuery)
            and (r := self.ranks.get(q.item_id)) is not None
            and r <= self.k
        )

    @property
    def line(self) -> str:
        line = gate(self.hits, len(self.queries), self.threshold, self.k)
        if self.gold_letters is not None and self.gold_letters < len(self.queries):
            line += f" (partial gold: {self.gold_letters}/{len(self.queries)} letters)"
        return line


def not_evaluated_line(n_pilot: int) -> str:
    return f"M1: NOT EVALUATED (no dev gold for {n_pilot} pilot letters)"


# --- point-in-time exclusions ------------------------------------------------------------------


@dataclass(frozen=True)
class PitExclusions:
    by_kind: dict[str, dict[str, int]]  # kind -> {pit_unavailable | not_in_corpus: count}
    ids: tuple[tuple[str, str, str], ...]  # (item id, gold target(s), reason)
    strict_dropped: int = 0  # eligible queries the strict-PIT row drops (all gold post-dates D)


def pit_exclusions(queries: Sequence[EvalQuery]) -> PitExclusions:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    ids: list[tuple[str, str, str]] = []
    for q in queries:
        for u in q.unavailable:
            reason = "pit_unavailable" if u.in_corpus else "not_in_corpus"
            counts[u.kind][reason] += 1
            ids.append((q.item_id, u.target, reason))
    return PitExclusions(
        {k: dict(sorted(v.items())) for k, v in sorted(counts.items())},
        tuple(sorted(ids)),
        sum(1 for q in queries if q.eligible and not q.strict_gold_chunks),
    )


# --- report ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ReportContext:
    title: str
    corpus_version: str
    corpus_profile: str
    chunk_manifest_sha256: str
    docs_manifest_sha256: str
    config_sha256: str  # the retrieval.yaml file
    context_config_sha256: str  # the sections that change a retrieval run
    index_lines: Sequence[str]
    warnings: Sequence[str]
    gold_label: str
    silver: bool


def _num(x: float | None) -> str:
    return "undefined" if x is None else f"{x:.3f}"


def _cell(m: Metric, few: bool) -> str:
    ci = "" if m.ci.lo is None or m.ci.hi is None else f" [{m.ci.lo:.2f}, {m.ci.hi:.2f}]"
    return f"{_num(m.value)}{ci}{' ⚠' if few else ''}"


def _row(label: str, b: Block, ks: Sequence[int]) -> str:
    few = b.n_families < 10
    cells = [_cell(b.recall[k], few) for k in ks]
    return (
        f"| {label} | {b.n} | {b.n_families} | " + " | ".join(cells) + f" | {_cell(b.mrr, few)} |"
    )


def _table(scores: RetrievalScores) -> list[str]:
    ks = scores.ks
    head = "| subset | queries | families | " + " | ".join(f"recall@{k}" for k in ks)
    lines = [head + f" | MRR@{max(ks)} |", "|" + "---|" * (len(ks) + 4)]
    lines.append(_row("all gold", scores.overall, ks))
    for name, b in scores.by_source.items():
        lines.append(_row(f"source: {name}", b, ks))
    for name, b in scores.by_kind.items():
        lines.append(_row(f"kind: {name}", b, ks))
    if scores.strict is not None:
        lines.append(_row("strict PIT (guidance issued after D excluded)", scores.strict, ks))
    return lines


def _m1_section(m1: M1Result) -> list[str]:
    lines = [
        f"## M1 gate ({m1.retriever})",
        "",
        f"**{m1.line}**",
        "",
        f"| letter_id | item_id | gold targets | first gold rank (top {max(KS)}) "
        f"| hit@{m1.k} | note |",
        "|---|---|---|---|---|---|",
    ]
    for q in m1.queries:
        if isinstance(q, M1Miss):
            lines.append(f"| {q.letter_id} | - | - | - | miss | {q.reason} |")
            continue
        rank = m1.ranks.get(q.item_id)
        hit = "yes" if rank is not None and rank <= m1.k else "no"
        targets = ", ".join(sorted(q.gold_targets))
        lines.append(
            f"| {q.letter_id} | {q.item_id} | {targets} | {rank or '>' + str(max(KS))} | {hit} | |"
        )
    return [*lines, ""]


def render_report(
    ctx: ReportContext,
    scores: Mapping[str, RetrievalScores],
    *,
    skipped: Mapping[str, str],
    m1: M1Result | None,
    pit: PitExclusions,
    status_line: str | None = None,
) -> str:
    """Deterministic markdown: ids and aggregates only. ``status_line`` replaces the gate line
    (NOT EVALUATED, silver). A gate line appears only with ``m1``."""
    out = [f"# {ctx.title}", "", f"**{BANNER}**", ""]
    if ctx.silver:
        out += [
            "**SILVER DIAGNOSTIC. This is not M1.** The references are letter-cited and resolved "
            "automatically, the queries are the pre-segmented letter regions that cite them "
            "(they usually contain the literal citation), and no human gold is involved. It shows "
            "retrieval behavior only; it must never be read as the gate.",
            "",
        ]
    if status_line is not None:
        out += [f"**{status_line}**", ""]
    out += [
        "## Inputs",
        "",
        f"- corpus: version {ctx.corpus_version}, profile {ctx.corpus_profile}",
        f"- chunk manifest sha256: {ctx.chunk_manifest_sha256}",
        f"- docs manifest sha256: {ctx.docs_manifest_sha256}",
        f"- retrieval config sha256 (file): {ctx.config_sha256}",
        f"- retrieval config sha256 (context sections): {ctx.context_config_sha256}",
        f"- gold: {ctx.gold_label}",
    ]
    out += [f"- index: {line}" for line in ctx.index_lines] or ["- index: none loaded"]
    out += [f"- index warning: {w}" for w in ctx.warnings] or ["- index warnings: none"]
    out += [f"- {name}: {why}" for name, why in sorted(skipped.items())]
    out.append("")
    if m1 is not None:
        out += _m1_section(m1)
    for name in sorted(
        scores, key=lambda n: (_RETRIEVER_ORDER.index(n) if n in _RETRIEVER_ORDER else 9, n)
    ):
        sc = scores[name]
        out += [f"## Retriever: {name}", ""]
        out += _table(sc)
        o = sc.overall
        out += [
            "",
            "95% CIs are family-cluster bootstraps; ⚠ marks fewer than 10 families (unreliable).",
            f"CI detail, recall@8: {fmt_ci(o.recall[8].ci) if 8 in o.recall else 'n/a'}",
            f"CI detail, MRR@{max(sc.ks)}: {fmt_ci(o.mrr.ci)}",
            "",
        ]
    out += ["## Point-in-time exclusions", ""]
    if pit.ids:
        out += [
            "Gold references with no chunk eligible on the letter date, by kind "
            "(not_in_corpus: no document at all; pit_unavailable: only ineligible versions):",
            "",
        ]
        for kind, c in pit.by_kind.items():
            out.append(f"- {kind}: " + ", ".join(f"{r} {n}" for r, n in c.items()))
        out += ["", "| item_id | gold target | reason |", "|---|---|---|"]
        out += [f"| {i} | {t} | {r} |" for i, t, r in pit.ids]
    else:
        out.append("None.")
    out += [
        "",
        f"Strict-PIT row: {pit.strict_dropped} eligible queries dropped (every gold chunk is "
        "guidance issued after the letter date).",
    ]
    return "\n".join(out) + "\n"


# --- running -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Retrievers:
    ready: dict[str, Retriever]
    skipped: dict[str, str]
    index_lines: list[str]
    warnings: list[str]


def build_retrievers(
    names: Sequence[str],
    store: ChunkStore,
    cfg: RetrievalConfig,
    *,
    version: str,
    manifest_dir: Path,
    indexes_dir: Path,
    device: str = "auto",
    encoder_factory: Callable[[RetrievalConfig, str], Encoder] = SentenceTransformerEncoder,
) -> Retrievers:
    """The requested retrievers. Dense (and so hybrid) is skipped with its reason when the
    ``[dense]`` extra, the embeddings or their meta are missing or do not match the corpus."""
    unknown = sorted(set(names) - set(_RETRIEVER_ORDER))
    if unknown:
        raise RetrievalEvalError(f"unknown retrievers {unknown}; choose from {_RETRIEVER_ORDER}")
    ready: dict[str, Retriever] = {}
    skipped: dict[str, str] = {}
    lines: list[str] = []
    warnings: list[str] = []
    bm25 = BM25Retriever(store, cfg) if {"bm25", "hybrid"} & set(names) else None
    if bm25 is not None:
        lines.append(
            f"bm25: built at load over {len(store)} chunks (k1 {cfg.bm25.k1}, b {cfg.bm25.b})"
        )
        if "bm25" in names:
            ready["bm25"] = bm25
    dense: Retriever | None = None
    if {"dense", "hybrid"} & set(names):
        reason = ""
        try:
            d = cfg.dense
            if d.revision is None:
                raise RetrievalError("dense.revision is not pinned in the config")
            meta_path = index_meta_path(manifest_dir, version, d.revision)
            emb = index_dir(indexes_dir, version, d.model, d.revision) / "embeddings.npy"
            loaded = load_dense_index(store, cfg, encoder_factory(cfg, device), meta_path, emb)
            dense = loaded.retriever
            warnings += loaded.warnings
            m = DenseIndexMeta.model_validate_json(meta_path.read_text("utf-8"))
            lines.append(
                f"dense: {m.model} revision {m.revision[:8]}, embeddings sha256 "
                f"{m.embeddings_sha256}, shape {list(m.shape)}, built under config sha256 "
                f"{m.config_sha256}"
            )
        except DenseUnavailableError:
            reason = "skipped (dense extra not installed)"
        except (RetrievalError, OSError, ValueError) as exc:
            reason = f"skipped (dense index unavailable: {exc})"
        if dense is not None and "dense" in names:
            ready["dense"] = dense
        elif dense is None:
            for n in ("dense", "hybrid"):
                if n in names:
                    skipped[n] = reason if n == "dense" else f"skipped (needs dense: {reason})"
    if "hybrid" in names and bm25 is not None and dense is not None:
        ready["hybrid"] = HybridRetriever(bm25, dense, cfg, store)
    return Retrievers(ready, skipped, lines, warnings)


def report_context(
    cfg: RetrievalConfig,
    cfg_sha: str,
    *,
    manifest_dir: Path,
    version: str,
    gold_label: str,
    silver: bool,
    r: Retrievers | None,
) -> ReportContext:
    _, _, meta_path = corpus_paths(manifest_dir, version)
    try:
        meta = CorpusMeta.model_validate_json(meta_path.read_text("utf-8"))
        corpus: tuple[str, str, str] = (
            meta.profile,
            meta.chunks_manifest_sha256,
            meta.docs_manifest_sha256,
        )
    except (OSError, ValueError):
        corpus = ("unavailable", "unavailable", "unavailable")
    return ReportContext(
        title=("Retrieval silver diagnostic" if silver else "Retrieval M1 gate")
        + f" - corpus {version}",
        corpus_version=version,
        corpus_profile=corpus[0],
        chunk_manifest_sha256=corpus[1],
        docs_manifest_sha256=corpus[2],
        config_sha256=cfg_sha,
        context_config_sha256=config_sha256(cfg),
        index_lines=[] if r is None else r.index_lines,
        warnings=[] if r is None else r.warnings,
        gold_label=gold_label,
        silver=silver,
    )


def run_evaluation(
    queries: Sequence[EvalQuery],
    retrievers: Retrievers,
    ctx: ReportContext,
    cfg: RetrievalConfig,
    *,
    pilot: Sequence[str],
    gold_letter_ids: Collection[str] | None,
    store: ChunkStore,
) -> tuple[str, list[str]]:
    """Score every ready retriever, apply the gate (never in silver mode), render the report.
    Returns the report text and the summary lines for the terminal."""
    ks = tuple(sorted(set(KS) | {cfg.m1.k}))
    strict_cache: dict[date, frozenset[str]] = {}

    def strict(on: date) -> frozenset[str]:
        if on not in strict_cache:
            mask = store.eligible(on, True)
            strict_cache[on] = frozenset(c for c, m in zip(store.chunk_ids, mask, strict=True) if m)
        return strict_cache[on]

    scores = {n: evaluate(queries, r, ks, strict=strict) for n, r in retrievers.ready.items()}
    m1: M1Result | None = None
    status: str | None
    if ctx.silver:
        status = "SILVER DIAGNOSTIC (not M1): letter-cited references, no human gold"
    elif "hybrid" not in retrievers.ready:
        why = retrievers.skipped.get("hybrid", "hybrid retriever not requested")
        status = f"M1: NOT EVALUATED (hybrid retriever did not run: {why})"
    else:
        picked = m1_queries(queries, pilot, cfg.m1.query_seed, gold_letter_ids=gold_letter_ids)
        eligible = [q for q in picked if isinstance(q, EvalQuery)]
        got = evaluate(eligible, retrievers.ready["hybrid"], ks)
        m1 = M1Result(
            "hybrid",
            picked,
            {r.item_id: r.first_rank for r in got.ranks},
            cfg.m1.k,
            cfg.m1.threshold,
            None if gold_letter_ids is None else len(set(pilot) & set(gold_letter_ids)),
        )
        status = None
    pit = pit_exclusions(queries)
    text = render_report(
        ctx, scores, skipped=retrievers.skipped, m1=m1, pit=pit, status_line=status
    )
    lines = [status if m1 is None and status else m1.line if m1 else ""]
    for n in sorted(scores, key=_RETRIEVER_ORDER.index):
        b = scores[n].overall
        cells = ", ".join(f"recall@{k} {_num(b.recall[k].value)}" for k in ks)
        lines.append(
            f"{n}: n={b.n} queries / {b.n_families} families; {cells}; "
            f"MRR@{max(ks)} {_num(b.mrr.value)}"
        )
    lines += [f"{n}: {why}" for n, why in sorted(retrievers.skipped.items())]
    return text, lines
