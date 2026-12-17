"""T4 remediation-plan scoring without gold plans (``crl-bench score remediation``).

Definitions (D-019 states the same; aggregates only, no letter, quote, action or passage text):

Samples. One run record of one (item, trial) is a sample; ``format_failure`` and ``refusal``
count as wrong in schema health (D-015 item 4), an ``error`` is missing. Only records of the
matrix's CURRENT cells are scored (``plan_matrix`` decides; a record of other inputs is stale and
counted). ``#g`` items have gold requests and (dev) gold deficiencies; ``#d`` items have the
model's own T1 requests, so every gold-based metric is ``#g`` only. Everything is reported per
(condition, inputs), with family cluster-bootstrap CIs.

Plans. Structure and coverage use ok, non-abstained plans. An action is *cited* when it has any
citation id; *in-context* ids are the item's frozen passages. Closed-book: any citation id is a
fabricated passage id (no passages were shown).

Verifier (RAG only; scores are read from the verifier cache, never computed here). An action is
*supported* at threshold tau when it is cited with at least one in-context id and its step score
(min over its claims of the max over its in-context passages) is at least tau. Uncited and
out-of-context-only actions are unsupported (section 3.6). An action that cites an out-of-context
id besides in-context ones keeps its score from the in-context ones (counted separately as
"mixed"). *Citation precision* = (action, cited passage) pairs whose own score (min over the
action's claims) is at least tau, over all cited pairs; out-of-context ids count as imprecise. It
is ALCE's precision simplified: there is no joint-support test over several passages. Truncated
pairs keep their score and are counted. A plan with any needed pair missing from the cache is
excluded from the verifier metrics and counted.

Request coverage (D-010, EXPLORATORY): claimed = requests named in at least one action's
``addresses_requests`` over all requests (ok, non-abstained plans of items with at least one
request); supported = requests addressed by at least one supported action; unsupported
specificity = non-``fda_explicit`` actions that are not supported over all actions. All are
self-reported links; the human audit checks them.

H3 (descriptive, no test): ORACLE minus RETRIEVAL on ``#g`` items present in both, pooled over
trials, family cluster-bootstrap CI.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal

from pydantic import ValidationError

from crl_bench.annotation.freeze import frozen_meta, labels_line
from crl_bench.annotation.silver import AI_DISCLOSURE, LABELS_LINE_AI
from crl_bench.evaluation.agreement import (
    N_RESAMPLES,
    BootstrapCI,
    cluster_bootstrap,
    fmt_ci,
    fmt_metric,
)
from crl_bench.evaluation.score import (
    DEV_BANNER,
    ScoreError,
    _chunk_is_gold,
    corpus_gold_targets,
    load_doc_targets,
)
from crl_bench.hashing import sha256_file
from crl_bench.pilot import NoCachedVersionError, discover_model_version
from crl_bench.prompts import load_prompt
from crl_bench.providers.config import ModelConfig
from crl_bench.retrieval.base import ChunkStore
from crl_bench.runs.contexts import LoadedContexts, usable_bundles
from crl_bench.runs.execute import plan_from_cache
from crl_bench.runs.matrix import (
    MatrixError,
    MatrixPlan,
    load_matrix,
    output_schemas,
    require_default_inputs,
    resolve_letters,
    t1_trial0_records,
)
from crl_bench.runs.report import records_of, require_ignored_output
from crl_bench.runs.runner import (
    gold_item_id,
    gold_t4_inputs,
    model_t4_inputs,
)
from crl_bench.runs.store import RunStore
from crl_bench.schemas import (
    ActionBasis,
    Condition,
    ContextBundle,
    GoldDeficiency,
    GoldLetter,
    LetterRecord,
    PlanStatus,
    RemediationOutput,
    Task,
    ThresholdLock,
)
from crl_bench.verification.base import (
    load_verifier_config,
    verifier_config_sha256,
    verifier_version,
)
from crl_bench.verification.support import (
    PlanSupport,
    ScoreIndex,
    VerifierCache,
    lookup_plan,
    read_index,
)

TAUS: Final = tuple(round(0.1 * i, 1) for i in range(1, 10))
PROVISIONAL_TAU: Final = 0.5
NOT_EVALUATED: Final = "NOT EVALUATED (run crl-bench verify run)"
PROVISIONAL_BANNER: Final = "PROVISIONAL threshold 0.5 (not locked, D-007)"
FULL_DEVSET_N: Final = 200
EXPLORATORY: Final = "exploratory (D-010): self-reported links, no paired test"


def require_release_lock(
    lock: ThresholdLock | None, manifest_dir: Path, annotation_dir: Path = Path("annotation")
) -> ThresholdLock:
    """A test-split score or audit needs the real dev set's lock (C-6, C-10, D-007): devset
    ``v1``, at least 200 units, and the manifest and the R1 label sheet on disk are the ones the
    lock was fitted on."""
    if lock is None:
        raise ScoreError("a test-split T4 score needs --threshold-lock (C-10, D-007)")
    if lock.devset != "v1" or lock.n_units < FULL_DEVSET_N:
        raise ScoreError(
            f"the threshold lock is for dev set {lock.devset!r} with {lock.n_units} units; a "
            f"test-split run needs the full dev set v1 (at least {FULL_DEVSET_N} units, C-6)"
        )
    manifest = manifest_dir / f"verifier-devset-{lock.devset}.json"
    if not manifest.is_file() or sha256_file(manifest) != lock.devset_manifest_sha256:
        raise ScoreError("the lock's dev set manifest sha256 does not match the file on disk")
    sheet = annotation_dir / f"verifier-dev-labels-{lock.devset}-R1.csv"
    if not sheet.is_file() or sha256_file(sheet) != lock.labels_sha256:
        raise ScoreError("the lock's R1 label sheet sha256 does not match the file on disk")
    return lock


def load_lock(path: Path) -> ThresholdLock:
    """The lock ``verify threshold`` wrote (the same model; unknown or missing keys refuse)."""
    try:
        return ThresholdLock.model_validate_json(path.read_text("utf-8"))
    except (OSError, ValueError, ValidationError) as exc:
        raise ScoreError(f"{path}: unreadable threshold lock ({type(exc).__name__})") from None


# --- samples -------------------------------------------------------------------------------


@dataclass(frozen=True)
class T4Sample:
    item_id: str
    family: str
    inputs: Literal["g", "d"]
    condition: Condition
    trial: int
    status: Literal["ok", "format_failure", "refusal"]
    repaired: bool
    out: RemediationOutput | None  # None for a failed sample
    n_requests: int
    unreadable: bool | None = None  # gold items only
    context_ids: frozenset[str] = frozenset()
    gold_in_context: frozenset[str] | None = None  # ``#g`` RAG: gold passages in the context
    inserted: frozenset[str] = frozenset()
    support: PlanSupport | None = None  # RAG plans with every needed score cached

    @property
    def plan(self) -> RemediationOutput | None:
        """The plan when it is a real one (ok and not an abstention)."""
        if self.out is None or self.out.status is PlanStatus.ABSTAIN:
            return None
        return self.out

    @property
    def abstained(self) -> bool:
        return self.out is not None and self.out.status is PlanStatus.ABSTAIN


Group = tuple[str, str]  # (condition value, inputs)


def _is_rag(s: T4Sample) -> bool:
    return s.condition is not Condition.CLOSED_BOOK


# --- action-level predicates ---------------------------------------------------------------


def _supported(support: PlanSupport, i: int, tau: float) -> bool:
    a = support.actions[i]
    return a.score is not None and a.score >= tau and not a.uncited and bool(a.cited_in_context)


def _pair_score(support: PlanSupport, i: int, pid: str) -> float:
    return min(c.passage_scores[pid] for c in support.actions[i].claims)


def _ratio(num: float, den: float) -> float | None:
    return None if den == 0 else num / den


# --- metrics (each takes samples, returns a rate or None) ----------------------------------


def first_attempt_pass(ss: Sequence[T4Sample]) -> float | None:
    return _ratio(sum(s.status == "ok" and not s.repaired for s in ss), len(ss))


def repaired_rate(ss: Sequence[T4Sample]) -> float | None:
    return _ratio(sum(s.repaired for s in ss), len(ss))


def format_failure_rate(ss: Sequence[T4Sample]) -> float | None:
    return _ratio(sum(s.status == "format_failure" for s in ss), len(ss))


def refusal_rate(ss: Sequence[T4Sample]) -> float | None:
    return _ratio(sum(s.status == "refusal" for s in ss), len(ss))


def abstention_rate(ss: Sequence[T4Sample]) -> float | None:
    return _ratio(sum(s.abstained for s in ss), len(ss))


def abstention_precision(ss: Sequence[T4Sample]) -> float | None:
    abst = [s for s in ss if s.abstained]
    return _ratio(sum(bool(s.unreadable) for s in abst), len(abst))


def abstention_recall(ss: Sequence[T4Sample]) -> float | None:
    unread = [s for s in ss if s.unreadable]
    return _ratio(sum(s.abstained for s in unread), len(unread))


def _plans(ss: Sequence[T4Sample]) -> list[RemediationOutput]:
    return [p for s in ss if (p := s.plan) is not None]


def uncited_share(ss: Sequence[T4Sample]) -> float | None:
    acts = [a for p in _plans(ss) for a in p.actions]
    return _ratio(sum(not a.citation_ids for a in acts), len(acts))


def actions_per_plan(ss: Sequence[T4Sample]) -> float | None:
    plans = _plans(ss)
    return _ratio(sum(len(p.actions) for p in plans), len(plans))


def invalid_request_indexes(ss: Sequence[T4Sample]) -> int:
    return sum(
        sum(i >= s.n_requests for a in p.actions for i in a.addresses_requests)
        for s in ss
        if (p := s.plan) is not None
    )


def fabricated_action_rate(ss: Sequence[T4Sample]) -> float | None:
    """Closed-book: actions with any citation id over all actions (no passages were shown)."""
    acts = [a for p in _plans(ss) for a in p.actions]
    return _ratio(sum(bool(a.citation_ids) for a in acts), len(acts))


def fabricated_plan_rate(ss: Sequence[T4Sample]) -> float | None:
    plans = _plans(ss)
    return _ratio(sum(any(a.citation_ids for a in p.actions) for p in plans), len(plans))


def in_context_id_rate(ss: Sequence[T4Sample]) -> float | None:
    num = den = 0
    for s in ss:
        if (p := s.plan) is None:
            continue
        for a in p.actions:
            ids = set(a.citation_ids)
            den += len(ids)
            num += len(ids & s.context_ids)
    return _ratio(num, den)


def out_of_context_share(ss: Sequence[T4Sample]) -> float | None:
    cited = [(s, a) for s in ss if (p := s.plan) for a in p.actions if a.citation_ids]
    return _ratio(sum(bool(set(a.citation_ids) - s.context_ids) for s, a in cited), len(cited))


def gold_cited_rate(ss: Sequence[T4Sample]) -> float | None:
    elig = [s for s in ss if s.plan is not None and s.gold_in_context]
    return _ratio(
        sum(
            bool(
                s.gold_in_context
                and {c for a in p.actions for c in a.citation_ids} & s.gold_in_context
            )
            for s in elig
            if (p := s.plan) is not None
        ),
        len(elig),
    )


def inserted_cited_rate(ss: Sequence[T4Sample]) -> float | None:
    elig = [s for s in ss if s.plan is not None and s.inserted]
    return _ratio(
        sum(
            bool({c for a in p.actions for c in a.citation_ids} & s.inserted)
            for s in elig
            if (p := s.plan) is not None
        ),
        len(elig),
    )


def claimed_coverage(ss: Sequence[T4Sample]) -> float | None:
    num = den = 0
    for s in ss:
        if (p := s.plan) is None or s.n_requests == 0:
            continue
        named = {i for a in p.actions for i in a.addresses_requests if 0 <= i < s.n_requests}
        num += len(named)
        den += s.n_requests
    return _ratio(num, den)


def _scored(ss: Sequence[T4Sample]) -> list[T4Sample]:
    return [s for s in ss if s.plan is not None and s.support is not None]


def make_supported_coverage(tau: float) -> Callable[[Sequence[T4Sample]], float | None]:
    def stat(ss: Sequence[T4Sample]) -> float | None:
        num = den = 0
        for s in _scored(ss):
            p, sup = s.plan, s.support
            if p is None or sup is None or s.n_requests == 0:
                continue
            named = {
                i
                for k, a in enumerate(p.actions)
                if _supported(sup, k, tau)
                for i in a.addresses_requests
                if 0 <= i < s.n_requests
            }
            num += len(named)
            den += s.n_requests
        return _ratio(num, den)

    return stat


def make_unsupported_specificity(tau: float) -> Callable[[Sequence[T4Sample]], float | None]:
    def stat(ss: Sequence[T4Sample]) -> float | None:
        num = den = 0
        for s in _scored(ss):
            p, sup = s.plan, s.support
            if p is None or sup is None:
                continue
            for k, a in enumerate(p.actions):
                den += 1
                num += a.basis is not ActionBasis.FDA_EXPLICIT and not _supported(sup, k, tau)
        return _ratio(num, den)

    return stat


def make_supported_share(
    tau: float, *, cited_only: bool = False, basis: ActionBasis | None = None
) -> Callable[[Sequence[T4Sample]], float | None]:
    def stat(ss: Sequence[T4Sample]) -> float | None:
        num = den = 0
        for s in _scored(ss):
            p, sup = s.plan, s.support
            if p is None or sup is None:
                continue
            for k, a in enumerate(p.actions):
                if cited_only and not a.citation_ids:
                    continue
                if basis is not None and a.basis is not basis:
                    continue
                den += 1
                num += _supported(sup, k, tau)
        return _ratio(num, den)

    return stat


def make_citation_precision(tau: float) -> Callable[[Sequence[T4Sample]], float | None]:
    def stat(ss: Sequence[T4Sample]) -> float | None:
        good = total = 0
        for s in _scored(ss):
            sup = s.support
            if sup is None:
                continue
            for k, a in enumerate(sup.actions):
                total += len(a.cited_in_context) + len(a.cited_out_of_context)
                good += sum(_pair_score(sup, k, pid) >= tau for pid in a.cited_in_context)
        return _ratio(good, total)

    return stat


def mixed_actions(ss: Sequence[T4Sample]) -> int:
    return sum(
        a.has_out_of_context and bool(a.cited_in_context)
        for s in _scored(ss)
        if s.support is not None
        for a in s.support.actions
    )


def truncated_claims(ss: Sequence[T4Sample]) -> int:
    return sum(
        c.truncated
        for s in _scored(ss)
        if s.support is not None
        for a in s.support.actions
        for c in a.claims
    )


# --- H3 (paired by item) -------------------------------------------------------------------


@dataclass(frozen=True)
class PairedItem:
    item_id: str
    family: str
    oracle: tuple[T4Sample, ...]
    retrieval: tuple[T4Sample, ...]


def paired_items(samples: Sequence[T4Sample]) -> list[PairedItem]:
    """``#g`` items with scored samples in both ORACLE and RETRIEVAL."""
    by: dict[tuple[str, str], list[T4Sample]] = {}
    for s in _scored(samples):
        if s.inputs == "g":
            by.setdefault((s.item_id, s.condition.value), []).append(s)
    out = []
    for item in sorted({i for i, _ in by}):
        o, r = by.get((item, "oracle")), by.get((item, "retrieval"))
        if o and r:
            out.append(PairedItem(item, o[0].family, tuple(o), tuple(r)))
    return out


def h3_difference(
    metric: Callable[[Sequence[T4Sample]], float | None],
) -> Callable[[list[PairedItem]], float | None]:
    def stat(items: list[PairedItem]) -> float | None:
        o = metric([s for it in items for s in it.oracle])
        r = metric([s for it in items for s in it.retrieval])
        return None if o is None or r is None else o - r

    return stat


# --- the report ----------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoreInfo:
    """What the header states (no timestamps: the report is deterministic)."""

    matrix: str
    split: str
    model: str
    model_version: str
    gold_label: str
    tau: float
    locked: bool
    verifier_version: str | None
    lock_sha256: str | None = None  # sha256 of the lock file
    devset: str | None = None  # the lock's dev set label and manifest sha
    devset_manifest_sha256: str | None = None
    n_cells: int = 0
    n_missing: int = 0
    n_stale: int = 0
    n_unscored_plans: int = 0
    n_other_verifier: int = 0  # cached scores of another verifier version or config: ignored
    scores_available: bool = False
    notes: list[str] = field(default_factory=list)


def _ci(
    ss: Sequence[T4Sample], stat: Callable[[Sequence[T4Sample]], float | None], n: int
) -> BootstrapCI:
    clusters: dict[str, list[T4Sample]] = {}
    for s in ss:
        clusters.setdefault(s.family, []).append(s)
    return cluster_bootstrap(clusters, lambda x: stat(x), n_resamples=n)


def _line(name: str, ss: Sequence[T4Sample], stat: Callable[[Sequence[T4Sample]], float | None],
          n: int, eligible: int | None = None) -> str:  # fmt: skip
    el = "" if eligible is None else f" (eligible {eligible})"
    return f"- {name}{el}: {fmt_metric(stat(ss))}; 95% CI {fmt_ci(_ci(ss, stat, n))}"


def _dist(counter: Counter[str]) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(counter.items())) or "none"


def _group_lines(g: Group, ss: Sequence[T4Sample], info: ScoreInfo, n: int) -> list[str]:
    cond, inputs = g
    rag = cond != Condition.CLOSED_BOOK.value
    plans = [s for s in ss if s.plan is not None]
    out = [f"### {cond} / #{inputs}", "", f"{len(ss)} samples; {len(plans)} real plans.", ""]
    out += ["Schema health (failures count as wrong, D-015 item 4):", ""]
    out += [
        _line("first-attempt pass", ss, first_attempt_pass, n),
        _line("repaired", ss, repaired_rate, n),
        _line("format_failure", ss, format_failure_rate, n),
        _line("refusal", ss, refusal_rate, n),
        "",
        "Status and abstention:",
        "",
        "- status distribution: "
        + _dist(Counter(s.out.status.value if s.out else s.status for s in ss)),
        _line("abstention rate", ss, abstention_rate, n),
    ]
    if inputs == "g":
        unread = sum(bool(s.unreadable) for s in ss)
        n_abst = sum(s.abstained for s in ss)
        out += [
            _line("abstention precision on UNREADABLE gold", ss, abstention_precision, n, n_abst),
            _line("abstention recall on UNREADABLE gold", ss, abstention_recall, n, unread),
        ]
    acts = [a for p in _plans(ss) for a in p.actions]
    sizes = sorted(len(p.actions) for p in _plans(ss))
    p50 = sizes[(len(sizes) - 1) // 2] if sizes else None
    out += ["", "Structure (real plans):", ""]
    out += [
        _line("actions per plan (mean)", ss, actions_per_plan, n, len(plans)),
        f"- actions per plan: p50 {p50 if p50 is not None else 'n/a'}, "
        f"max {max(sizes) if sizes else 'n/a'}",
        "- basis distribution: " + _dist(Counter(a.basis.value for a in acts)),
        _line("uncited actions", ss, uncited_share, n, len(acts)),
        f"- assumptions {sum(len(p.assumptions) for p in _plans(ss))}, missing-information "
        f"items {sum(len(p.missing_information) for p in _plans(ss))}",
        f"- invalid_request_index: {invalid_request_indexes(ss)}",
        "",
        "Citation validity (gold-free):",
        "",
    ]
    if not rag:
        out += [
            _line("fabricated passage ids: actions with any citation id", ss,
                  fabricated_action_rate, n, len(acts)),
            _line("fabricated passage ids: plans with any", ss, fabricated_plan_rate, n,
                  len(plans)),
        ]  # fmt: skip
    else:
        out += [
            _line("in-context id rate", ss, in_context_id_rate, n),
            _line("actions citing an out-of-context id", ss, out_of_context_share, n),
        ]
        if inputs == "g":
            n_gold = sum(1 for s in plans if s.gold_in_context)
            out.append(_line("gold-passage citation rate", ss, gold_cited_rate, n, n_gold))
        if cond == Condition.ORACLE.value:
            n_ins = sum(1 for s in plans if s.inserted)
            out.append(_line("inserted-gold-passage citation rate", ss, inserted_cited_rate, n,
                             n_ins))  # fmt: skip
    out += ["", f"Request coverage, {EXPLORATORY}:", ""]
    n_req = sum(1 for s in plans if s.n_requests)
    out.append(_line("claimed coverage", ss, claimed_coverage, n, n_req))
    if rag and info.scores_available:
        out += [
            _line("supported request coverage", ss, make_supported_coverage(info.tau), n),
            _line("unsupported specificity", ss, make_unsupported_specificity(info.tau), n),
        ]
    elif rag:
        out.append(f"- supported request coverage, unsupported specificity: {NOT_EVALUATED}")
    if rag:
        out += ["", "Verifier support:", ""]
        if not info.scores_available:
            out.append(f"- {NOT_EVALUATED}")
        else:
            tau = info.tau
            scored = _scored(ss)
            out.append(
                f"- tau {tau}; plans with complete scores {len(scored)} of {len(plans)}; "
                f"mixed in/out-of-context actions {mixed_actions(ss)}; "
                f"claims with truncated input {truncated_claims(ss)} (they keep their score)"
            )
            out += [
                _line("share of supported steps", ss, make_supported_share(tau), n),
                _line("share of supported steps, cited actions only", ss,
                      make_supported_share(tau, cited_only=True), n),
                _line("citation precision (ALCE simplified)", ss, make_citation_precision(tau), n),
            ]  # fmt: skip
            for b in ActionBasis:
                out.append(
                    f"- supported share, basis {b.value}: "
                    f"{fmt_metric(make_supported_share(tau, basis=b)(ss))}"
                )
    out.append("")
    return out


def _h3_lines(samples: Sequence[T4Sample], info: ScoreInfo, n: int) -> list[str]:
    items = paired_items(samples)
    out = ["## H3 (descriptive): ORACLE minus RETRIEVAL on #g items in both", ""]
    if not info.scores_available:
        return [*out, f"- {NOT_EVALUATED}", ""]
    out.append(
        f"{len(items)} paired items; tau {info.tau}. Each rate is pooled over the actions (or "
        "cited pairs) of all trials of the items drawn, so an item with more actions weighs "
        "more. The paired test itself is Week 7."
    )
    out.append("")
    clusters: dict[str, list[PairedItem]] = {}
    for it in items:
        clusters.setdefault(it.family, []).append(it)
    for name, metric in (
        ("share of supported steps", make_supported_share(info.tau)),
        ("citation precision", make_citation_precision(info.tau)),
    ):
        stat = h3_difference(metric)
        ci = cluster_bootstrap(clusters, stat, n_resamples=n)
        out.append(f"- {name}, difference: {fmt_metric(stat(items))}; 95% CI {fmt_ci(ci)}")
    out.append("")
    return out


def _sensitivity_lines(samples: Sequence[T4Sample], info: ScoreInfo) -> list[str]:
    out = ["## Threshold sensitivity", ""]
    if not info.scores_available:
        return [*out, f"- {NOT_EVALUATED}", ""]
    groups = sorted({(s.condition.value, s.inputs) for s in samples if _is_rag(s)})
    taus = sorted({*TAUS, info.tau})
    out.append("Share of supported steps / citation precision per tau; last column: H3 "
               "difference in supported share (oracle minus retrieval, #g).")  # fmt: skip
    out.append("")
    head = "| tau | " + " | ".join(f"{c}/#{i}" for c, i in groups) + " | H3 diff |"
    out += [head, "|" + "---|" * (len(groups) + 2)]
    items = paired_items(samples)
    for t in taus:
        cells = []
        for c, i in groups:
            ss = [s for s in samples if (s.condition.value, s.inputs) == (c, i)]
            cells.append(
                f"{fmt_metric(make_supported_share(t)(ss))} / "
                f"{fmt_metric(make_citation_precision(t)(ss))}"
            )
        diff = h3_difference(make_supported_share(t))(items)
        mark = _lock_mark(info) if t == info.tau and info.locked else ""
        out.append(f"| {t}{mark} | " + " | ".join(cells) + f" | {fmt_metric(diff)} |")
    out.append("")
    return out


def _lock_note(info: ScoreInfo) -> str:
    """A release lock is "(locked)"; a lock of another dev set (the v1-smoke practice draw) is
    a practice lock and never reads as locked."""
    if info.devset not in (None, "v1"):
        return f" (practice lock: {info.devset})"
    return " (locked)"


def _lock_mark(info: ScoreInfo) -> str:
    return " (locked)" if info.devset in (None, "v1") else " (practice lock)"


def render_t4_report(
    samples: Sequence[T4Sample], info: ScoreInfo, *, n_resamples: int = N_RESAMPLES
) -> str:
    lines = [f"# T4 remediation score: {info.matrix} / {info.model}", ""]
    if info.split == "dev":
        lines += [f"**{DEV_BANNER}**", ""]
    if not info.locked:
        lines += [f"**{PROVISIONAL_BANNER}**", ""]
    lines += [
        "## Setup",
        "",
        f"- matrix `{info.matrix}` ({info.split}); gold {info.gold_label}; model `{info.model}`, "
        f"version `{info.model_version}`",
        f"- verifier {info.verifier_version or 'none'}"
        + ("" if info.scores_available else " (no cached scores)")
        + f"; tau {info.tau}"
        + (_lock_note(info) if info.locked else " (provisional)"),
        *(
            [
                f"- threshold lock sha256 `{info.lock_sha256}`; dev set {info.devset} manifest "
                f"sha256 `{info.devset_manifest_sha256}`"
            ]
            if info.locked
            else []
        ),
        f"- expected cells {info.n_cells}; missing (absent or error) {info.n_missing}; "
        f"stale records excluded {info.n_stale}; plans without complete scores "
        f"{info.n_unscored_plans}; other-verifier scores excluded {info.n_other_verifier}",
        *[f"- {n}" for n in info.notes],
        "",
        "Every CI is a percentile cluster-bootstrap over families. No text of any letter, quote, "
        "action or passage is in this report.",
        "",
        "## Per condition and input kind",
        "",
    ]
    groups = sorted({(s.condition.value, s.inputs) for s in samples})
    for g in groups:
        lines += _group_lines(g, [s for s in samples if (s.condition.value, s.inputs) == g],
                              info, n_resamples)  # fmt: skip
    lines += _h3_lines(samples, info, n_resamples)
    lines += _sensitivity_lines(samples, info)
    return "\n".join(lines).rstrip() + "\n"


# --- collecting samples from the run cache --------------------------------------------------


@dataclass(frozen=True)
class Collected:
    samples: list[T4Sample]
    n_cells: int
    n_missing: int  # cells with no completed record (absent or error)
    n_stale: int  # records of other inputs than the current cell's, excluded
    n_unscored_plans: int  # RAG plans with a needed pair absent from the verifier cache


def collect_samples(
    *,
    plan: MatrixPlan,
    store: RunStore,
    model: str,
    family_of: Mapping[str, str],
    gold_defs: Mapping[str, GoldDeficiency],
    n_requests: Mapping[str, int],
    usable: Mapping[tuple[str, Condition], Mapping[str, ContextBundle]],
    chunk_store: ChunkStore | None,
    doc_targets: Mapping[str, tuple[str, ...]],
    index: ScoreIndex | None,
) -> Collected:
    """Samples of the matrix's CURRENT T4 cells (stale records are excluded and counted)."""
    cells = [c for c in plan.cells if c.task is Task.T4_REMEDIATION and c.model == model]
    recs, stale = records_of(store, cells)

    def text_of(chunk_id: str) -> str:
        if chunk_store is None:
            raise ScoreError("passage text is needed to read verifier scores")
        return chunk_store.texts[chunk_store.position[chunk_id]]

    samples: list[T4Sample] = []
    missing = unscored = 0
    for cell in sorted(cells, key=lambda c: (c.condition.value, c.inputs, c.item_id, c.trial)):
        rec = recs.get(cell)
        if rec is None or rec.status == "error":
            missing += 1
            continue
        out = (
            RemediationOutput.model_validate_json(rec.raw_response)
            if rec.status == "ok" and rec.raw_response is not None
            else None
        )
        inputs: Literal["g", "d"] = "g" if cell.inputs == "g" else "d"
        gold = gold_defs.get(cell.item_id)
        ctx: frozenset[str] = frozenset()
        gold_in: frozenset[str] | None = None
        inserted: frozenset[str] = frozenset()
        support: PlanSupport | None = None
        if cell.condition is not Condition.CLOSED_BOOK:
            bundle = usable.get((model, cell.condition), {}).get(cell.item_id)
            if bundle is None:
                missing += 1
                continue
            ctx = frozenset(bundle.passage_ids)
            inserted = frozenset(bundle.inserted_gold)
            if gold is not None:
                targets = corpus_gold_targets(gold)
                gold_in = frozenset(c for c in ctx if _chunk_is_gold(c, targets, doc_targets))
            real = out is not None and out.status is not PlanStatus.ABSTAIN
            if real and out is not None and index is not None and chunk_store is not None:
                support = lookup_plan(out, bundle.passage_ids, text_of, index)
                unscored += support is None
        status: Literal["ok", "format_failure", "refusal"] = (
            rec.status if rec.status in ("ok", "format_failure", "refusal") else "format_failure"
        )
        samples.append(
            T4Sample(
                cell.item_id,
                family_of[cell.item_id.split("#", 1)[0]],
                inputs,
                cell.condition,
                cell.trial,
                status,
                rec.repaired,
                out,
                n_requests.get(cell.item_id, 0),
                None if gold is None else gold.unreadable,
                ctx,
                gold_in,
                inserted,
                support,
            )
        )
    return Collected(samples, len(cells), missing, sum(stale.values()), unscored)


def select_scores(cache: VerifierCache, version: str, config_sha256: str) -> tuple[ScoreIndex, int]:
    """The cached scores of exactly this verifier version and config, and how many cached
    scores of any other version or config were ignored."""
    index = read_index(cache, version, config_sha256)
    return index, len(cache.iter_records()) - len(index)


def default_out_path(split: str, matrix: str, model: str) -> Path:
    name = f"score-t4-{matrix}-{model}.md"
    return Path("runs/reports" if split == "test" else "reports") / name


def gold_label(golds: Sequence[GoldLetter], version: str | None, gold_dir: Path) -> str:
    """The report header's gold line; ``version`` is the frozen gold (None: an unfrozen dev file),
    whose meta says what the labels are. The AI-only line always carries the disclosure."""
    if not golds:
        return "none (model inputs only)"
    line = labels_line(golds, frozen_meta(version, gold_dir) if version else None)
    return f"{len(golds)} letters; {line}" + (
        f". {AI_DISCLOSURE}" if LABELS_LINE_AI in line else ""
    )


def run_score_remediation(
    *,
    matrix: str,
    model: str,
    lock: Path | None,
    matrix_path: Path,
    runs_dir: Path,
    manifest_dir: Path,
    gold_dir: Path,
    contexts_dir: Path,
    corpus_dir: Path,
    retrieval_config: Path,
    export: str,
    tag_exists: Callable[[str], bool],
    cfgs: Mapping[str, ModelConfig],
    annotation_dir: Path = Path("annotation"),
    verifier_path: Path = Path("configs/verifier.yaml"),
    contexts: LoadedContexts | None = None,
    chunk_store: ChunkStore | None = None,
    doc_targets: Mapping[str, tuple[str, ...]] | None = None,
    model_version: str | None = None,
    n_resamples: int = N_RESAMPLES,
) -> tuple[str, Path, str]:
    """The report text, the path it belongs at and the split. Reads the run cache, the frozen
    contexts and the verifier cache; never calls a model or a verifier."""
    from crl_bench.runs.contexts import load_contexts

    m, _ = load_matrix(matrix_path, matrix)
    if "T4" not in m.tasks:
        raise MatrixError(f"matrix {m.name!r} has no T4 task")
    if model not in m.models:
        raise MatrixError(f"--model {model!r} is not in matrix {m.name!r}: {m.models}")
    m = m.model_copy(update={"models": [model]})
    require_default_inputs(m, manifest_dir=manifest_dir, gold_dir=gold_dir, export=export)
    resolved = resolve_letters(  # the C2 gate, before anything else is read
        m, manifest_dir=manifest_dir, gold_dir=gold_dir, export=export, tag_exists=tag_exists
    )
    locked = load_lock(lock) if lock is not None else None
    if m.split == "test":
        require_release_lock(locked, manifest_dir, annotation_dir)
    out_path = default_out_path(m.split, m.name, model)
    store = RunStore(runs_dir)
    t1 = load_prompt(m.prompts.T1)
    try:
        version = model_version or discover_model_version(
            store.cache, model, t1, resolved.letter_ids
        )
    except NoCachedVersionError:
        version = "unknown"
    loaded = contexts if contexts is not None else load_contexts(
        m, manifest_dir=manifest_dir, contexts_root=contexts_dir
    )  # fmt: skip
    plan = plan_from_cache(
        m, resolved.letter_ids, store, {model: version}, loaded, resolved.golds, cfgs=cfgs
    )
    usable = usable_bundles(loaded, {model: version}, t1.sha256)
    manifest = manifest_dir / f"openfda-crl-{export}.jsonl"
    rows = [LetterRecord.model_validate_json(x) for x in manifest.read_text("utf-8").splitlines()]
    family_of = {r.letter_id: r.family_id for r in rows}
    gold_defs = {
        gold_item_id(g.letter_id, i): d
        for g in resolved.golds
        for i, d in enumerate(g.deficiencies, 1)
    }
    requests = {k: len(v[1]) for k, v in gold_t4_inputs(resolved.golds).items()}
    if "model" in m.t23_inputs:
        t1_recs = t1_trial0_records(
            store.cache, m, {model: version}, t1.sha256, schemas=output_schemas(cfgs), cfgs=cfgs
        )[model]
        requests.update(
            {k: len(v[1]) for k, v in model_t4_inputs(resolved.letter_ids, t1_recs).items()}
        )
    rag = any(c is not Condition.CLOSED_BOOK for c in m.conditions)
    if rag and doc_targets is None:
        doc_targets = load_doc_targets(manifest_dir, str(m.corpus))
    notes: list[str] = []
    vcache = VerifierCache(runs_dir / "verifier")
    index: ScoreIndex | None = None
    v_version: str | None = None
    if locked is not None:
        v_version, v_config = locked.verifier_version, locked.config_sha256
    else:  # the configured verifier: cached scores of any other version are ignored
        vcfg, _ = load_verifier_config(verifier_path)
        v_version, v_config = verifier_version(vcfg), verifier_config_sha256(vcfg)
    index, n_other = select_scores(vcache, v_version, v_config)
    if index is not None and len(index) == 0:
        index = None
    if index is not None and chunk_store is None and rag:
        from crl_bench.corpus.config import load_retrieval_config

        try:
            rcfg, _ = load_retrieval_config(retrieval_config)
            chunk_store = ChunkStore.load(corpus_dir, manifest_dir, str(m.corpus), rcfg.pit)
        except (FileNotFoundError, ValueError) as exc:
            notes.append(f"verifier scores not read: no corpus text here ({type(exc).__name__})")
            index = None
    got = collect_samples(
        plan=plan, store=store, model=model, family_of=family_of, gold_defs=gold_defs,
        n_requests=requests, usable=usable, chunk_store=chunk_store,
        doc_targets=doc_targets or {}, index=index,
    )  # fmt: skip
    label = gold_label(resolved.golds, None if m.dev_gold is not None else m.gold, gold_dir)
    info = ScoreInfo(
        matrix=m.name, split=m.split, model=model, model_version=version, gold_label=label,
        tau=locked.tau if locked else PROVISIONAL_TAU, locked=locked is not None,
        lock_sha256=sha256_file(lock) if lock is not None else None,
        devset=locked.devset if locked else None,
        devset_manifest_sha256=locked.devset_manifest_sha256 if locked else None,
        verifier_version=v_version, n_cells=got.n_cells, n_missing=got.n_missing,
        n_stale=got.n_stale, n_unscored_plans=got.n_unscored_plans, n_other_verifier=n_other,
        scores_available=index is not None, notes=notes,
    )  # fmt: skip
    return render_t4_report(got.samples, info, n_resamples=n_resamples), out_path, m.split


def write_t4_report(
    text: str, path: Path, split: str, is_ignored: Callable[[Path], bool] | None = None
) -> None:
    from crl_bench.io import atomic_write_text

    if split == "test":
        require_ignored_output(path, is_ignored)
    atomic_write_text(path, text)
