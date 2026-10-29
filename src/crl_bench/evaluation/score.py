"""Model-vs-gold scoring for T1, T2, T3 and the RQ4 reliability metrics.

Every definition below is also stated in decision D-016 ("Scoring definitions"); the two must
agree. The report holds aggregates only: no letter text, no quotes, no per-item labels.

Samples. One run record of one (item, trial) is one sample. A record whose status is ``error`` is
a missing sample (never scored). ``format_failure`` and ``refusal`` are samples that count as
wrong (D-015 item 4); they carry no confidence. Everything is pooled over the trials present, so
pass@1, accuracy and ECE are measured on the same samples (D-015 item 3).

T1 (RQ1). ``t1_match`` per (letter, trial) sample; counts are pooled to micro precision, recall
and F1 (a failed or abstaining sample predicts nothing). Quote tiers are counted over all
predicted quotes. D-010 request coverage, per MATCHED PAIR: for each matched (gold, predicted)
deficiency pair, a gold FDA_REQUEST span is covered when at least 0.8 of its tokens (casefolded,
punctuation stripped) occur in one ``fda_requests`` entry of that predicted deficiency; the
denominator is all gold requests. APPROXIMATE (token containment, not semantics).

T2 (RQ2), gold-input items ``<letter>#g<idx>``. Accuracy and macro-F1 exclude UNREADABLE gold
items (codebook v1.3). Correct means ``primary_category`` equals the gold primary. A model
abstention (``abstain_reason`` set) or a failed sample on a readable item is incorrect; an
abstention on an UNREADABLE item is a correct abstention. Abstention precision = abstentions on
UNREADABLE items / all abstentions; recall = abstentions on UNREADABLE items / UNREADABLE items
(every sample of an UNREADABLE item). Macro-F1 averages F1 over the categories that occur in the
gold or among the predictions of the readable samples (the class set varies per bootstrap
resample). ECE uses 10 equal-width confidence bins ([0, 0.1], (0.1, 0.2] ... (0.9, 1.0], Guo et
al. 2017) over answered readable samples (abstentions, failures and UNREADABLE items excluded).
Risk-coverage sorts the same samples by confidence descending and reports the error rate of the
top ceil(c N) at c = 0.2 ... 1.0; AURC is the mean over k = 1..N of the error rate of the top k.
Within a block of equal confidences the risk is the expectation under random tie-breaking (the
block's error rate applies to its share of the top k). The secondary category is reported as a
secondary-match rate (equal to the gold secondary, both absent counting as equal) over the same
samples; it is not part of accuracy.

T3 (RQ3). Each predicted reference string is resolved with ``resolve_all`` (``resolve_text`` for a
bare title) on the letter date. Gold targets are the targets of the gold references whose status
is resolved or ambiguous. A predicted reference offers its resolved targets, and for an ICH code
without a revision (ambiguous) its code. Hit@1 / Hit@3 (document level): a hit when any of the
first k resolved CITATIONS (in order within a reference string and across strings; an
unresolved string contributes none) is a target that matches a gold target. Matching: CFR is
hierarchical (a predicted section matches the gold part or the same section; a predicted part
matches only the gold part), ICH matches at code level when either side lacks a revision and
exactly otherwise, guidance and statute targets match exactly. Section-level Hit@3 is CFR only,
exact section, over items whose gold has a CFR section. Items with no gold target (for the
annotator_chosen view: no annotator_chosen target) are not eligible. Citation statuses per kind
use the pilot's view (guidance absent from the catalog is ``unverifiable``; CFR "paragraph not
checked" is its own bucket). The nonexistent-citation rate is verified_invalid rows over all
predicted rows (only CFR sections and ICH codes beyond the family range can be verified_invalid).
Hit@k does not de-duplicate: a citation repeated across reference strings takes a rank for every
occurrence. Closed-book ``citation_ids`` are fabricated passage ids and are counted separately.

RQ4. Records are grouped by RunKey minus (trial_id, seed). The trial set is every trial id in
``--trials N`` (0..N-1), else the distinct ids present. A group is complete when every trial in
the set has a non-error record (``missing_runs`` decides); only complete groups are scored and the
rest are listed. pass@1 is the mean single-sample accuracy; pass^k the share of readable items
correct on all k trials (k trials present, at least 2); the expected value under independence is
pass@1 raised to k; run-to-run agreement is the mean over items of the share of trial pairs whose
primary category agrees (a failure or abstention is the label "no answer").

All intervals are percentile cluster-bootstrap 95% CIs that resample families
(``agreement.cluster_bootstrap``), printed with ``agreement.fmt_ci`` and its warnings.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from functools import partial
from itertools import combinations
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from crl_bench.annotation.freeze import load_gold
from crl_bench.annotation.tasks import committed_text_hashes, load_canonical
from crl_bench.evaluation.agreement import (
    N_RESAMPLES,
    BootstrapCI,
    cluster_bootstrap,
    fmt_ci,
    fmt_metric,
)
from crl_bench.evaluation.t1 import T1Match, t1_match
from crl_bench.pilot_refs import resolve_reference_string, shown_status
from crl_bench.pilot_scored import paragraph_not_checked
from crl_bench.prompts import load_prompt
from crl_bench.references.resolve import Catalogs, load_catalogs
from crl_bench.runs.cache import ResponseCache
from crl_bench.runs.missing import ExpectedRun, MissingRun, missing_runs
from crl_bench.schemas import (
    Category,
    ClassificationMappingOutput,
    Condition,
    ExtractionOutput,
    GoldDeficiency,
    GoldLetter,
    GoldReference,
    LetterRecord,
    ResolvedReference,
    RunKey,
    RunRecord,
    Task,
)

ECE_BINS: Final = 10
COVERAGES: Final = (20, 40, 60, 80, 100)  # percent
REQUEST_CONTAINMENT: Final = 0.8
DEV_BANNER: Final = "DEV — not a headline result"
NO_ANSWER: Final = "no answer"
PARAGRAPH_NOT_CHECKED: Final = "paragraph not checked"
KINDS: Final = ("cfr", "ich", "fda_guidance", "statute")
H1_CAVEAT: Final = (
    "H1 caveat: only CFR sections and ICH codes beyond the catalog's family range can be "
    "verified_invalid. The guidance catalog is current-only, so a guidance title the resolver "
    "cannot find is `unverifiable` (it may be invented, a paraphrase, generic, or withdrawn); "
    "guidance existence needs the human audit. This rate is therefore a lower bound on "
    "nonexistent citations and is not a measure of guidance hallucination."
)


class ScoreError(ValueError):
    """Scoring refused: stale anchor, mixed run parameters, ambiguous model version."""


# --- anchor and gold items -----------------------------------------------------------------


def check_anchor(golds: Sequence[GoldLetter], committed: Mapping[str, str]) -> None:
    """Refuse when a gold letter's text hash differs from the committed extraction manifest."""
    bad = sorted(g.letter_id for g in golds if committed.get(g.letter_id) != g.text_sha256)
    if bad:
        raise ScoreError(
            f"gold text_sha256 differs from the committed extraction anchor for {len(bad)} "
            f"letter(s), e.g. {bad[:3]}; the canonical text changed since the gold was labelled"
        )


@dataclass(frozen=True)
class GoldItem:
    item_id: str  # ``<letter_id>#g<idx>``
    letter_id: str
    family: str
    deficiency: GoldDeficiency


def gold_item_index(golds: Sequence[GoldLetter], family_of: Mapping[str, str]) -> list[GoldItem]:
    from crl_bench.runs.runner import gold_item_id

    return [
        GoldItem(gold_item_id(g.letter_id, i), g.letter_id, family_of[g.letter_id], d)
        for g in golds
        for i, d in enumerate(g.deficiencies, 1)
    ]


# --- sample selection ----------------------------------------------------------------------


def _relevant(
    records: Sequence[RunRecord],
    *,
    model: str,
    model_version: str | None,
    task: Task,
    condition: Condition,
    prompt_sha256: str,
    item_ids: set[str],
) -> list[RunRecord]:
    return [
        r
        for r in records
        if r.key.model == model
        and r.key.task is task
        and r.key.condition is condition
        and r.key.prompt_sha256 == prompt_sha256
        and r.key.item_id in item_ids
        and (model_version is None or r.key.model_version == model_version)
    ]


def select_records(
    records: Sequence[RunRecord],
    *,
    model: str,
    model_version: str | None,
    task: Task,
    condition: Condition,
    prompt_sha256: str,
    item_ids: set[str],
) -> list[RunRecord]:
    """Records of one task for these items; refuses several versions, parameter sets or schemas.

    Also refuses several surviving records for one (item, trial).
    """
    out = _relevant(
        records,
        model=model,
        model_version=model_version,
        task=task,
        condition=condition,
        prompt_sha256=prompt_sha256,
        item_ids=item_ids,
    )
    versions = sorted({r.key.model_version for r in out})
    if len(versions) > 1:
        raise ScoreError(f"{task.value}: several model versions {versions}; pass --model-version")
    shapes = {_group_params(r.key) for r in out}
    if len(shapes) > 1:
        raise ScoreError(
            f"{task.value}: records carry {len(shapes)} different parameter sets (excluding "
            "seed and trial); score one temperature/budget at a time"
        )
    schemas = sorted({r.key.output_schema_sha256 for r in out})
    if len(schemas) > 1:
        raise ScoreError(f"{task.value}: several output schemas {schemas}; score one at a time")
    pairs = Counter((r.key.item_id, r.key.trial_id) for r in out)
    if dup := sum(n > 1 for n in pairs.values()):
        raise ScoreError(
            f"{task.value}: {dup} (item, trial) pair(s) have several cached records; "
            "pass --model-version or score one run set at a time"
        )
    return sorted(out, key=lambda r: (r.key.item_id, r.key.trial_id))


def select_current(
    records: Sequence[RunRecord],
    *,
    inputs: Mapping[str, str],
    trials: Sequence[int] | None,
    model: str,
    model_version: str | None,
    task: Task,
    condition: Condition,
    prompt_sha256: str,
    item_ids: set[str],
) -> tuple[list[RunRecord], int]:
    """``select_records`` over only the records that match an expected run, plus the stale count.

    ``inputs`` maps item_id to the input_sha256 the current gold produces. A record of this
    task, model, prompt and items whose input differs (cached against an older gold) or whose
    trial is outside ``trials`` is dropped and counted before any refusal check.
    """
    mine = _relevant(
        records,
        model=model,
        model_version=model_version,
        task=task,
        condition=condition,
        prompt_sha256=prompt_sha256,
        item_ids=item_ids,
    )
    keep = [
        r
        for r in mine
        if inputs.get(r.key.item_id) == r.key.input_sha256
        and (trials is None or r.key.trial_id in trials)
    ]
    chosen = select_records(
        keep,
        model=model,
        model_version=model_version,
        task=task,
        condition=condition,
        prompt_sha256=prompt_sha256,
        item_ids=item_ids,
    )
    return chosen, len(mine) - len(keep)


def _group_params(key: RunKey) -> str:
    p = {k: v for k, v in key.params.items() if k not in ("seed", "trial_id")}
    return json.dumps(p, sort_keys=True)


# --- bootstrap helpers ---------------------------------------------------------------------


def _clusters[T](items: Sequence[T], family: Callable[[T], str]) -> dict[str, list[T]]:
    out: dict[str, list[T]] = defaultdict(list)
    for it in items:
        out[family(it)].append(it)
    return dict(out)


def _boot[T](
    items: Sequence[T],
    family: Callable[[T], str],
    stat: Callable[[list[T]], float | None],
    n_resamples: int,
) -> BootstrapCI:
    return cluster_bootstrap(_clusters(items, family), stat, n_resamples=n_resamples)


def _ratio(num: float, den: float) -> float | None:
    return None if den == 0 else num / den


# --- T1 ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class T1Sample:
    letter_id: str
    family: str
    trial: int
    n_gold: int
    n_pred: int
    n_match: int
    tiers: tuple[str, ...]  # tier of every predicted quote
    n_tier3_match: int
    n_req_gold: int
    n_req_covered: int


def _tokens(text: str) -> set[str]:
    """Casefolded word tokens, punctuation stripped (local to scoring; the pilot's differs)."""
    return set(re.findall(r"\w+", text.casefold()))


def _request_covered(gold_request: str, predicted: Sequence[str]) -> bool:
    g = _tokens(gold_request)
    if not g:
        return False
    return any(len(g & _tokens(p)) / len(g) >= REQUEST_CONTAINMENT for p in predicted)


def t1_sample(
    gold: GoldLetter,
    family: str,
    trial: int,
    text: str,
    output: ExtractionOutput | None,
) -> T1Sample:
    """Score one (letter, trial); ``output`` None is a failed sample that predicts nothing."""
    preds = [] if output is None else list(output.deficiencies)
    m: T1Match = t1_match(gold.deficiencies, preds, text)
    gold_requests = sum(len(d.fda_requests) for d in gold.deficiencies)
    covered = sum(
        _request_covered(req.quote, preds[pair.pred_idx].fda_requests)
        for pair in m.matched
        for req in gold.deficiencies[pair.gold_idx].fda_requests
    )
    return T1Sample(
        gold.letter_id,
        family,
        trial,
        len(gold.deficiencies),
        len(preds),
        len(m.matched),
        tuple(m.pred_tiers),
        len(m.tier3_matches),
        gold_requests,
        covered,
    )


def t1_prf(samples: Sequence[T1Sample]) -> tuple[float | None, float | None, float | None]:
    """Micro precision, recall, F1 pooled over samples (None over an empty denominator)."""
    n_match = sum(s.n_match for s in samples)
    p = _ratio(n_match, sum(s.n_pred for s in samples))
    r = _ratio(n_match, sum(s.n_gold for s in samples))
    if p is None or r is None:
        return p, r, None
    f1 = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return p, r, f1


def request_coverage(samples: Sequence[T1Sample]) -> float | None:
    return _ratio(sum(s.n_req_covered for s in samples), sum(s.n_req_gold for s in samples))


# --- T2 ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class T2Sample:
    item_id: str
    letter_id: str
    family: str
    trial: int
    gold_primary: Category
    gold_secondary: Category | None
    unreadable: bool
    answered: bool  # a valid output without abstain_reason
    abstained: bool  # a valid output with abstain_reason
    primary: Category | None
    secondary: Category | None
    confidence: float | None

    @property
    def correct(self) -> bool:
        return self.answered and self.primary == self.gold_primary

    @property
    def label(self) -> str:
        return self.primary.value if self.answered and self.primary else NO_ANSWER


def parse_t23(rec: RunRecord) -> ClassificationMappingOutput | None:
    if rec.status != "ok" or rec.raw_response is None:
        return None
    try:
        return ClassificationMappingOutput.model_validate_json(rec.raw_response)
    except ValidationError:
        return None


def t2_sample(item: GoldItem, trial: int, out: ClassificationMappingOutput | None) -> T2Sample:
    d = item.deficiency
    abstained = out is not None and out.abstain_reason is not None
    answered = out is not None and not abstained
    return T2Sample(
        item.item_id,
        item.letter_id,
        item.family,
        trial,
        d.primary_category,
        d.secondary_category,
        d.unreadable,
        answered,
        abstained,
        out.primary_category if out and answered else None,
        out.secondary_category if out and answered else None,
        out.confidence if out else None,
    )


def readable(samples: Sequence[T2Sample]) -> list[T2Sample]:
    return [s for s in samples if not s.unreadable]


def accuracy(samples: Sequence[T2Sample]) -> float | None:
    rs = readable(samples)
    return _ratio(sum(s.correct for s in rs), len(rs))


def macro_f1(samples: Sequence[T2Sample]) -> float | None:
    rs = readable(samples)
    if not rs:
        return None
    classes = {s.gold_primary for s in rs} | {s.primary for s in rs if s.primary is not None}
    total = 0.0
    for c in classes:
        tp = sum(s.primary == c and s.gold_primary == c for s in rs)
        fp = sum(s.primary == c and s.gold_primary != c for s in rs)
        fn = sum(s.primary != c and s.gold_primary == c for s in rs)
        total += 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)
    return total / len(classes)


def abstention(samples: Sequence[T2Sample]) -> tuple[float | None, float | None]:
    """(precision, recall) of abstaining on UNREADABLE gold items."""
    abstained = [s for s in samples if s.abstained]
    unreadable = [s for s in samples if s.unreadable]
    hit = sum(s.abstained and s.unreadable for s in samples)
    return _ratio(hit, len(abstained)), _ratio(hit, len(unreadable))


def secondary_match_rate(samples: Sequence[T2Sample]) -> float | None:
    ans = [s for s in readable(samples) if s.answered]
    return _ratio(sum(s.secondary == s.gold_secondary for s in ans), len(ans))


def _confident(samples: Sequence[T2Sample]) -> list[T2Sample]:
    """Answered readable samples: the population of ECE and risk-coverage."""
    return [s for s in readable(samples) if s.answered and s.confidence is not None]


def ece(samples: Sequence[T2Sample]) -> float | None:
    ans = _confident(samples)
    if not ans:
        return None
    bins: dict[int, list[T2Sample]] = defaultdict(list)
    for s in ans:
        conf = s.confidence or 0.0
        # (lo, hi]; 0 in bin 0. Round to 1e-9 first so a float such as 0.1 * 3 = 0.30000000000000004
        # does not leave its bin; a confidence 1e-7 above an edge still moves to the next bin.
        bins[max(0, -(-round(conf * 1_000_000_000) // 100_000_000) - 1)].append(s)
    total = 0.0
    for members in bins.values():
        acc = sum(s.correct for s in members) / len(members)
        conf = sum(s.confidence or 0.0 for s in members) / len(members)
        total += len(members) / len(ans) * abs(acc - conf)
    return total


def _expected_errors(samples: Sequence[T2Sample]) -> list[float]:
    """Expected number of errors among the top k, k = 1..N, under random tie-breaking: inside a
    block of equal confidence the block's error rate applies to its share of the top k."""
    ordered = sorted(_confident(samples), key=lambda s: -(s.confidence or 0.0))
    out: list[float] = []
    errors_before = 0
    pos = 0
    while pos < len(ordered):
        end = pos
        while end < len(ordered) and ordered[end].confidence == ordered[pos].confidence:
            end += 1
        block_errors = sum(not s.correct for s in ordered[pos:end])
        size = end - pos
        out += [errors_before + j * block_errors / size for j in range(1, size + 1)]
        errors_before += block_errors
        pos = end
    return out


def risk_coverage(samples: Sequence[T2Sample]) -> dict[int, float] | None:
    """Expected error rate of the most confident ceil(c N) samples, c in percent."""
    errs = _expected_errors(samples)
    n = len(errs)
    if n == 0:
        return None
    return {
        pct: errs[max(1, -(-n * pct // 100)) - 1] / max(1, -(-n * pct // 100)) for pct in COVERAGES
    }


def aurc(samples: Sequence[T2Sample]) -> float | None:
    errs = _expected_errors(samples)
    if not errs:
        return None
    return sum(e / k for k, e in enumerate(errs, 1)) / len(errs)


# --- T3 ------------------------------------------------------------------------------------

ICH_TARGET = re.compile(r"^([EQSM]\d+[A-Z]?)(\(R\d+\))?$")


def split_cfr(target: str) -> tuple[str, str | None] | None:
    if not target.startswith("21 CFR "):
        return None
    part, _, sec = target[len("21 CFR ") :].partition(".")
    return part, (f"{part}.{sec}" if sec else None)


def targets_match(pred: str, gold: str) -> bool:
    """Document-level match of one predicted and one gold target (see the module docstring)."""
    pc, gc = split_cfr(pred), split_cfr(gold)
    if pc is not None or gc is not None:
        if pc is None or gc is None or pc[0] != gc[0]:
            return False
        return gc[1] is None or pc[1] == gc[1]  # gold part: any section of it; else exact section
    pi, gi = ICH_TARGET.match(pred), ICH_TARGET.match(gold)
    if pi is not None or gi is not None:
        if pi is None or gi is None or pi[1] != gi[1]:
            return False
        return pi[2] is None or gi[2] is None or pi[2] == gi[2]
    return pred == gold


def _cfr_sections(targets: Sequence[str] | frozenset[str]) -> frozenset[str]:
    return frozenset(c[1] for t in targets if (c := split_cfr(t)) is not None and c[1])


def offered_targets(found: Sequence[ResolvedReference]) -> tuple[str, ...]:
    """The citations a predicted reference string yields, in order: resolved targets; an ICH code
    that is ambiguous only because the model omitted the revision yields its bare code."""
    out: list[str] = []
    for r in found:
        if r.status.value == "resolved":
            out += r.targets
        elif r.status.value == "ambiguous" and r.ref.kind == "ich":
            out += [t.split("(")[0] for t in r.targets]
    return tuple(dict.fromkeys(out))


@dataclass(frozen=True)
class RefRowLite:
    kind: str
    status: str  # as shown: ``unverifiable`` for catalog-absent guidance / ICH
    reason: str


@dataclass(frozen=True)
class T3Sample:
    item_id: str
    letter_id: str
    family: str
    trial: int
    gold_targets: frozenset[str]
    gold_chosen_targets: frozenset[str]
    offers: tuple[tuple[str, ...], ...]  # per predicted reference string: its citations, in order
    rows: tuple[RefRowLite, ...]
    n_refs: int
    n_fabricated_refs: int  # references with a non-empty citation_ids
    n_fabricated_ids: int


STATUTE_PREFIXES: Final = ("FD&C Act", "PHS Act")  # statutes are not in the retrieval corpus


def counted_gold_references(d: GoldDeficiency) -> list[tuple[GoldReference, list[str]]]:
    """The gold references that count for retrieval: status resolved or ambiguous (D-016 item 5),
    each with its corpus targets (statutes dropped); a reference with none is left out."""
    out: list[tuple[GoldReference, list[str]]] = []
    for r in d.references:
        if r.status.value in ("resolved", "ambiguous"):
            targets = [t for t in r.targets if not t.startswith(STATUTE_PREFIXES)]
            if targets:
                out.append((r, targets))
    return out


def gold_targets(d: GoldDeficiency, *, chosen_only: bool = False) -> frozenset[str]:
    return frozenset(
        t
        for r in d.references
        if r.status.value in ("resolved", "ambiguous")
        and (not chosen_only or r.source == "annotator_chosen")
        for t in r.targets
    )


def t3_sample(
    item: GoldItem,
    trial: int,
    out: ClassificationMappingOutput | None,
    letter_date: date | None,
    catalogs: Catalogs,
) -> T3Sample:
    offers: list[tuple[str, ...]] = []
    rows: list[RefRowLite] = []
    n_fab_refs = n_fab_ids = 0
    refs = [] if out is None else out.references
    for ref in refs:
        found, _fallback = resolve_reference_string(ref.reference, letter_date, catalogs)
        offers.append(offered_targets(found))
        rows.extend(
            RefRowLite(r.ref.kind, shown_status(r.ref.kind, r.status.value, r.reason), r.reason)
            for r in found
        )
        n_fab_refs += bool(ref.citation_ids)
        n_fab_ids += len(ref.citation_ids)
    return T3Sample(
        item.item_id,
        item.letter_id,
        item.family,
        trial,
        gold_targets(item.deficiency),
        gold_targets(item.deficiency, chosen_only=True),
        tuple(offers),
        tuple(rows),
        len(refs),
        n_fab_refs,
        n_fab_ids,
    )


def _ranked(s: T3Sample) -> list[str]:
    """Resolved citations in order, within each reference string and across strings."""
    return [t for offer in s.offers for t in offer]


def hit_at_k(s: T3Sample, k: int, *, chosen_only: bool = False) -> bool | None:
    """Document-level Hit@k; None when the item has no (annotator_chosen) gold target."""
    gold = s.gold_chosen_targets if chosen_only else s.gold_targets
    if not gold:
        return None
    return any(targets_match(p, g) for p in _ranked(s)[:k] for g in gold)


def section_hit_at_k(s: T3Sample, k: int, *, chosen_only: bool = False) -> bool | None:
    """CFR section-level Hit@k (exact section); None without a gold CFR section."""
    gold = _cfr_sections(s.gold_chosen_targets if chosen_only else s.gold_targets)
    if not gold:
        return None
    return bool(_cfr_sections(_ranked(s)[:k]) & gold)


def hit_rate(
    samples: Sequence[T3Sample],
    fn: Callable[[T3Sample], bool | None],
) -> float | None:
    vals = [v for s in samples if (v := fn(s)) is not None]
    return _ratio(sum(vals), len(vals))


def n_eligible(samples: Sequence[T3Sample], fn: Callable[[T3Sample], bool | None]) -> int:
    return sum(fn(s) is not None for s in samples)


def nonexistent_rate(samples: Sequence[T3Sample]) -> float | None:
    rows = [r for s in samples for r in s.rows]
    return _ratio(sum(r.status == "verified_invalid" for r in rows), len(rows))


# --- RQ4 -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Rq4Item:
    item_id: str
    family: str
    unreadable: bool
    correct: tuple[bool, ...]  # per trial
    labels: tuple[str, ...]  # primary category or NO_ANSWER, per trial


def group_key(key: RunKey) -> tuple[str, ...]:
    """A RunKey minus (trial_id, seed): what the trials of one item share."""
    return (
        key.task.value,
        key.condition.value,
        key.item_id,
        key.model,
        key.model_version,
        key.prompt_sha256,
        key.input_sha256,
        key.output_schema_sha256,
        _group_params(key),
    )


def _trial_key(key: RunKey, trial: int) -> RunKey:
    """The key of ``trial`` in ``key``'s group (the seed is base seed + trial, D-015 item 3)."""
    seed = key.params.get("seed")
    params = dict(key.params)
    if isinstance(seed, int) and not isinstance(seed, bool):
        params["seed"] = seed - key.trial_id + trial
    params["trial_id"] = trial
    return key.model_copy(update={"params": params, "trial_id": trial})


def _trial_ids(records: Sequence[RunRecord], trials: int | None) -> list[int]:
    """The one trial rule: ``trials`` (0..trials-1) or the distinct trial ids present."""
    return list(range(trials)) if trials is not None else sorted({r.key.trial_id for r in records})


def rq4_groups(
    records: Sequence[RunRecord], cache: ResponseCache, trials: int | None = None
) -> tuple[list[list[RunRecord]], int, list[MissingRun]]:
    """Complete groups (sorted by trial), the trial count k, and the missing runs of the rest.

    k is ``trials`` or the number of distinct trial ids present. Completeness is decided by
    ``missing_runs`` on the exact cache key of every expected trial.
    """
    groups: dict[tuple[str, ...], dict[int, RunRecord]] = defaultdict(dict)
    for r in records:
        groups[group_key(r.key)][r.key.trial_id] = r
    ids = _trial_ids(records, trials)
    k = len(ids)
    expected = {
        gk: [_trial_key(next(iter(g.values())).key, t) for t in ids] for gk, g in groups.items()
    }
    gaps = missing_runs([key for keys in expected.values() for key in keys], cache)
    missing_keys = {(m.item_id, m.trial) for m in gaps}
    complete = [
        [groups[gk][t] for t in ids]
        for gk in sorted(groups)
        if k > 0
        and all(t in groups[gk] and (groups[gk][t].key.item_id, t) not in missing_keys for t in ids)
    ]
    return complete, k, gaps


def rq4_items(
    complete: Sequence[Sequence[RunRecord]], index: Mapping[str, GoldItem]
) -> list[Rq4Item]:
    out: list[Rq4Item] = []
    for trials in complete:
        item = index[trials[0].key.item_id]
        samples = [t2_sample(item, rec.key.trial_id, parse_t23(rec)) for rec in trials]
        out.append(
            Rq4Item(
                item.item_id,
                item.family,
                item.deficiency.unreadable,
                tuple(s.correct for s in samples),
                tuple(s.label for s in samples),
            )
        )
    return out


def rq4_pass_at_1(items: Sequence[Rq4Item]) -> float | None:
    rs = [i for i in items if not i.unreadable]
    n = sum(len(i.correct) for i in rs)
    return _ratio(sum(sum(i.correct) for i in rs), n)


def rq4_pass_hat_k(items: Sequence[Rq4Item]) -> float | None:
    rs = [i for i in items if not i.unreadable]
    if not rs or min(len(i.correct) for i in rs) < 2:
        return None
    return sum(all(i.correct) for i in rs) / len(rs)


def rq4_independence(items: Sequence[Rq4Item]) -> float | None:
    """Expected pass^k if every trial were an independent draw at the observed pass@1."""
    p = rq4_pass_at_1(items)
    rs = [i for i in items if not i.unreadable]
    if p is None or not rs:
        return None
    return p ** len(rs[0].correct)


def rq4_buckets(items: Sequence[Rq4Item]) -> list[tuple[int, int, float | None]]:
    """(number of correct trials, items, mean pairwise agreement) for every count 0..k."""
    rs = [i for i in items if not i.unreadable]
    k = max((len(i.correct) for i in rs), default=0)
    return [
        (n, len(b := [i for i in rs if sum(i.correct) == n]), rq4_agreement(b))
        for n in range(k + 1)
    ]


def rq4_agreement(items: Sequence[Rq4Item]) -> float | None:
    """Mean over items (UNREADABLE included) of the share of trial pairs with the same label."""
    shares = [
        sum(a == b for a, b in combinations(i.labels, 2))
        / (len(i.labels) * (len(i.labels) - 1) / 2)
        for i in items
        if len(i.labels) >= 2
    ]
    return None if not shares else sum(shares) / len(shares)


# --- the report ----------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoreSetup:
    """Everything the report header states; no timestamps, so the output is deterministic."""

    gold_version: str
    split: str
    model: str
    model_version: str
    condition: str
    t1_prompt: str
    t1_prompt_sha256: str
    t23_prompt: str
    t23_prompt_sha256: str
    export: str
    anchor_digest: str  # sha256 over the committed (letter_id, text_sha256) pairs
    headline: bool
    excluded_stale: int = 0  # cached records not matching an expected run (older gold input)


@dataclass(frozen=True)
class LetterInfo:
    text: str
    letter_date: date | None
    family: str


def _fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def _line(name: str, value: float | None, ci: BootstrapCI) -> str:
    return f"- {name}: {fmt_metric(value)}; 95% CI {fmt_ci(ci)}"


def _t1_stat(i: int, samples: Sequence[T1Sample]) -> float | None:
    return t1_prf(samples)[i]


def _t1_section(samples: Sequence[T1Sample], n_resamples: int) -> list[str]:
    def fam(s: T1Sample) -> str:
        return s.family

    out = ["## T1 extraction (RQ1)", ""]
    out.append(
        "Predicted quotes are matched to gold spans one-to-one (IoU >= 0.5 on furniture-free "
        f"characters, symmetric 3x length bound); {len(samples)} (letter, trial) samples."
    )
    out.append("")
    prf = t1_prf(samples)
    for i, name in enumerate(("precision", "recall", "F1")):
        ci = _boot(samples, fam, partial(_t1_stat, i), n_resamples)
        out.append(_line(f"micro {name}", prf[i], ci))
    out.append(
        f"- counts: gold {sum(s.n_gold for s in samples)}, predicted "
        f"{sum(s.n_pred for s in samples)}, matched {sum(s.n_match for s in samples)}"
    )
    tiers: Counter[str] = Counter(t for s in samples for t in s.tiers)
    total = sum(tiers.values())
    verbatim = tiers["1"] + tiers["2"] + tiers["2h"]
    out.append(
        "- predicted-quote tiers (1 exact, 2 whitespace, 2h modulo page furniture are verbatim; "
        "3 near-verbatim; 0 not located): "
        + ", ".join(f"{t} {tiers[t]}" for t in ("1", "2", "2h", "3", "0"))
        + f" of {total}; verbatim {_fmt(_ratio(verbatim, total))}"
    )
    out.append(f"- matches resting on a tier-3 location: {sum(s.n_tier3_match for s in samples)}")
    out.append(
        _line(
            "D-010 request coverage (APPROXIMATE: per matched pair, token containment >= 0.8 "
            "against that predicted deficiency's fda_requests; denominator all gold requests)",
            request_coverage(samples),
            _boot(samples, fam, request_coverage, n_resamples),
        )
    )
    out.append(
        f"  - gold FDA_REQUEST spans {sum(s.n_req_gold for s in samples)}, covered "
        f"{sum(s.n_req_covered for s in samples)}"
    )
    out.append("")
    return out


def _t2_section(samples: Sequence[T2Sample], n_resamples: int) -> list[str]:
    def fam(s: T2Sample) -> str:
        return s.family

    n_read = len(readable(samples))
    out = ["## T2 classification, gold-input items (RQ2)", ""]
    out.append(
        f"{len(samples)} samples ({n_read} on readable items; {len(samples) - n_read} on "
        "UNREADABLE items, excluded from accuracy and macro-F1 and used as abstention items)."
    )
    out.append("")
    out.append(_line("accuracy", accuracy(samples), _boot(samples, fam, accuracy, n_resamples)))
    out.append(_line("macro-F1", macro_f1(samples), _boot(samples, fam, macro_f1, n_resamples)))
    out.append(
        "  - the macro-F1 class set (categories in gold or predictions) varies per bootstrap "
        "resample, so its CI is approximate"
    )
    out.append(
        _line(
            f"ECE ({ECE_BINS} equal-width bins; answered readable samples)",
            ece(samples),
            _boot(samples, fam, ece, n_resamples),
        )
    )
    prec, rec = abstention(samples)
    out.append(
        f"- abstentions: {sum(s.abstained for s in samples)} "
        f"(on UNREADABLE items {sum(s.abstained and s.unreadable for s in samples)}); "
        f"abstention precision {fmt_metric(prec)}, recall {fmt_metric(rec)}"
    )
    out.append(
        "- failed samples (format_failure or refusal), counted incorrect on readable items: "
        f"{sum(not s.answered and not s.abstained for s in samples)}"
    )
    out.append(
        _line(
            "secondary-match rate (answered readable samples; not part of accuracy)",
            secondary_match_rate(samples),
            _boot(samples, fam, secondary_match_rate, n_resamples),
        )
    )
    rc = risk_coverage(samples)
    out.append(
        f"- risk-coverage over {len(_confident(samples))} answered readable samples "
        f"(answered fraction {_fmt(_ratio(len(_confident(samples)), n_read))} of {n_read} "
        "readable samples; expected error rate of the most confident fraction, ties averaged "
        "over random tie-breaking):"
    )
    out += ["", "| coverage | error |", "|---|---|"]
    out += [f"| {pct / 100:.1f} | {_fmt(None if rc is None else rc[pct])} |" for pct in COVERAGES]
    out.append("")
    out.append(_line("AURC", aurc(samples), _boot(samples, fam, aurc, n_resamples)))
    out.append("")
    return out


def _t3_section(samples: Sequence[T3Sample], condition: str, n_resamples: int) -> list[str]:
    def fam(s: T3Sample) -> str:
        return s.family

    out = ["## T3 guidance mapping (RQ3)", ""]
    out.append(f"{len(samples)} samples; references resolved on each letter's date.")
    out.append(
        "Hit@k ranks resolved citations in order, within each reference string and across "
        "strings, and takes the first k citations; an unresolved string contributes none. So "
        'Hit@3 is not "any of the (at most 3) reference strings": a string that packs several '
        "citations uses several ranks, and a citation repeated across strings is not "
        "de-duplicated (each occurrence takes a rank). Eligible samples include UNREADABLE "
        "items, abstained and failed samples (eligible misses)."
    )
    out.append("")
    views: list[tuple[str, Callable[[T3Sample], bool | None]]] = [
        ("document-level Hit@1", lambda s: hit_at_k(s, 1)),
        ("document-level Hit@3", lambda s: hit_at_k(s, 3)),
        ("CFR section-level Hit@3", lambda s: section_hit_at_k(s, 3)),
        ("annotator_chosen only, document-level Hit@1", lambda s: hit_at_k(s, 1, chosen_only=True)),
        ("annotator_chosen only, document-level Hit@3", lambda s: hit_at_k(s, 3, chosen_only=True)),
        (
            "annotator_chosen only, CFR section-level Hit@3",
            lambda s: section_hit_at_k(s, 3, chosen_only=True),
        ),
    ]
    for name, fn in views:
        out.append(
            _line(
                f"{name} (eligible samples {n_eligible(samples, fn)})",
                hit_rate(samples, fn),
                _boot(samples, fam, partial(hit_rate, fn=fn), n_resamples),
            )
        )
    out.append("")
    rows = [row for s in samples for row in s.rows]
    out.append(
        "Citation status of predicted rows (a string can give several rows; guidance and ICH "
        'codes absent from the catalog are "unverifiable"; CFR "paragraph not checked" is its '
        "own column):"
    )
    out += [
        "",
        "| kind | resolved | paragraph not checked | ambiguous | unresolved | unverifiable | "
        "verified_invalid | rows |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for kind in KINDS:
        of_kind = [row for row in rows if row.kind == kind]
        pnc = sum(paragraph_not_checked(r.status, r.reason) for r in of_kind)
        res = sum(r.status == "resolved" for r in of_kind) - pnc
        cells = [
            sum(r.status == st for r in of_kind)
            for st in ("ambiguous", "unresolved", "unverifiable", "verified_invalid")
        ]
        out.append(
            f"| {kind} | {res} | {pnc} | " + " | ".join(map(str, cells)) + f" | {len(of_kind)} |"
        )
    out.append("")
    out.append(
        _line(
            "nonexistent-citation rate (verified_invalid / all predicted rows)",
            nonexistent_rate(samples),
            _boot(samples, fam, nonexistent_rate, n_resamples),
        )
    )
    out.append(f"- {H1_CAVEAT}")
    if condition == Condition.CLOSED_BOOK.value:
        out.append(
            "- closed-book fabricated passage ids (non-empty citation_ids; no passages were "
            f"supplied): {sum(s.n_fabricated_refs for s in samples)} references in "
            f"{sum(s.n_fabricated_refs > 0 for s in samples)} samples, "
            f"{sum(s.n_fabricated_ids for s in samples)} ids"
        )
    out.append("")
    return out


def _rq4_section(
    t23_records: Sequence[RunRecord],
    index: Mapping[str, GoldItem],
    cache: ResponseCache,
    trials: int | None,
    n_resamples: int,
) -> list[str]:
    def fam(i: Rq4Item) -> str:
        return i.family

    complete, k, gaps = rq4_groups(t23_records, cache, trials)
    items = rq4_items(complete, index)
    n_groups = len({group_key(r.key) for r in t23_records})
    out = ["## RQ4 reliability", ""]
    out.append(
        f"{n_groups} groups (items); {len(complete)} complete with k = {k} trial(s); "
        f"{n_groups - len(complete)} incomplete groups excluded."
    )
    if gaps:
        ids = sorted({f"{m.item_id} trial {m.trial} ({m.reason})" for m in gaps})
        more = f"; +{len(ids) - 25} more" if len(ids) > 25 else ""
        out.append("- incomplete: " + "; ".join(ids[:25]) + more)
    out.append("")
    out.append(
        _line(
            "pass@1 (mean single-trial accuracy)",
            rq4_pass_at_1(items),
            _boot(items, fam, rq4_pass_at_1, n_resamples),
        )
    )
    if k < 2:
        out.append(f"- pass^k: n/a (needs at least 2 trials; {k} present)")
        out.append("- expected pass^k under independence: n/a")
        out.append("- run-to-run agreement: n/a (needs at least 2 trials)")
    else:
        out.append(
            _line(
                f"pass^{k} (share of readable items correct on all {k} trials)",
                rq4_pass_hat_k(items),
                _boot(items, fam, rq4_pass_hat_k, n_resamples),
            )
        )
        out.append(
            f"- expected p^{k} under independence (pass@1^{k}): "
            f"{fmt_metric(rq4_independence(items))}; "
            "D-004: the gap between observed and expected is mostly arithmetic"
        )
        out.append(
            _line(
                "run-to-run agreement (mean pairwise primary_category agreement)",
                rq4_agreement(items),
                _boot(items, fam, rq4_agreement, n_resamples),
            )
        )
    same = [
        t2_sample(index[rec.key.item_id], rec.key.trial_id, parse_t23(rec))
        for group in complete
        for rec in group
    ]
    out.append(f"- accuracy and ECE on the same {len(same)} complete-group samples:")
    for name, fn in (("accuracy", accuracy), ("ECE", ece)):
        out.append("  " + _line(name, fn(same), _boot(same, lambda t: t.family, fn, n_resamples)))
    if k >= 2:
        out += [
            "",
            "Items by number of correct trials (readable items; mean pairwise agreement of "
            "primary_category within the bucket; D-004 per-item disagreement against accuracy):",
            "",
            "| correct trials | items | mean pairwise agreement |",
            "|---|---|---|",
        ]
        for n_ok, count, agree in rq4_buckets(items):
            out.append(f"| {n_ok} of {k} | {count} | {_fmt(agree)} |")
    out.append("")
    return out


def render_score(
    setup: ScoreSetup,
    golds: Sequence[GoldLetter],
    letters: Mapping[str, LetterInfo],
    t1_records: Sequence[RunRecord],
    t23_records: Sequence[RunRecord],
    cache: ResponseCache,
    catalogs: Catalogs,
    *,
    expected_trials: int | None = None,
    n_resamples: int = N_RESAMPLES,
) -> str:
    """Render the score report. Aggregates only; the same inputs give the same bytes."""
    family_of = {lid: info.family for lid, info in letters.items()}
    items = gold_item_index(golds, family_of)
    index = {i.item_id: i for i in items}
    gold_by_letter = {g.letter_id: g for g in golds}
    t1_samples = [
        t1_sample(
            gold_by_letter[r.key.item_id],
            family_of[r.key.item_id],
            r.key.trial_id,
            letters[r.key.item_id].text,
            _parse_t1(r),
        )
        for r in t1_records
        if r.status != "error"
    ]
    t2_samples: list[T2Sample] = []
    t3_samples: list[T3Sample] = []
    for rec in t23_records:
        if rec.status == "error":
            continue
        item = index[rec.key.item_id]
        parsed = parse_t23(rec)
        t2_samples.append(t2_sample(item, rec.key.trial_id, parsed))
        date_ = letters[item.letter_id].letter_date
        t3_samples.append(t3_sample(item, rec.key.trial_id, parsed, date_, catalogs))

    trial_ids = _trial_ids((*t1_records, *t23_records), expected_trials)
    k_expected = len(trial_ids)
    expected = _expected(setup, golds, items, letters, trial_ids)
    gaps = missing_runs(expected, cache)
    by_reason = Counter(m.reason for m in gaps)
    n_def = sum(len(g.deficiencies) for g in golds)
    n_unread = sum(d.unreadable for g in golds for d in g.deficiencies)
    undated = sum(letters[g.letter_id].letter_date is None for g in golds)

    out: list[str] = []
    if setup.split == "dev":
        out += [f"> **{DEV_BANNER}**", ""]
    out += [
        f"# Score report: {setup.model} on gold {setup.gold_version} ({setup.split})",
        "",
        "Aggregates only: no letter text, no quotes, no per-item labels. All CIs are percentile "
        "cluster-bootstrap 95% intervals that resample families (D-016, Scoring definitions).",
        "",
        "## Setup",
        "",
        f"- gold: {setup.gold_version}, split `{setup.split}`; "
        + ("headline-eligible (test split)" if setup.headline else "not a headline result"),
        f"- model: `{setup.model}` @ `{setup.model_version}`; condition `{setup.condition}`",
        f"- T1 prompt: `{setup.t1_prompt}` (sha256 {setup.t1_prompt_sha256})",
        f"- T2+T3 prompt: `{setup.t23_prompt}` (sha256 {setup.t23_prompt_sha256})",
        f"- letters export {setup.export}; canonical-text anchor digest {setup.anchor_digest}",
        f"- gold letters {len(golds)}, families {len({family_of[g.letter_id] for g in golds})}, "
        f"deficiencies {n_def} ({n_unread} UNREADABLE)",
        f"- letters without a letter date: {undated} (CFR section existence is unverifiable)",
        f"- expected samples ({k_expected} trial(s); T1 per letter, T2+T3 per gold item): "
        f"{len(expected)}; missing {len(gaps)} (absent {by_reason['absent']}, "
        f"error {by_reason['error']}); missing samples are not scored",
        f"- excluded stale records: {setup.excluded_stale}",
        "",
    ]
    out += _t1_section(t1_samples, n_resamples)
    out += _t2_section(t2_samples, n_resamples)
    out += _t3_section(t3_samples, setup.condition, n_resamples)
    out += _rq4_section(t23_records, index, cache, expected_trials, n_resamples)
    return "\n".join(out) + "\n"


def _parse_t1(rec: RunRecord) -> ExtractionOutput | None:
    if rec.status != "ok" or rec.raw_response is None:
        return None
    try:
        return ExtractionOutput.model_validate_json(rec.raw_response)
    except ValidationError:
        return None


def _input_shas(
    golds: Sequence[GoldLetter], items: Sequence[GoldItem], letters: Mapping[str, LetterInfo]
) -> tuple[dict[str, str], dict[str, str]]:
    """Expected input_sha256 per T1 letter and per T2+T3 gold item, from the current gold."""
    from crl_bench.hashing import canonical_json, sha256_text
    from crl_bench.runs.runner import deficiency_item

    t1 = {
        g.letter_id: sha256_text(canonical_json({"letter_text": letters[g.letter_id].text}))
        for g in golds
    }
    t23 = {
        it.item_id: sha256_text(
            canonical_json(dict(deficiency_item(it.item_id, it.deficiency.quote).fields))
        )
        for it in items
    }
    return t1, t23


def _expected(
    setup: ScoreSetup,
    golds: Sequence[GoldLetter],
    items: Sequence[GoldItem],
    letters: Mapping[str, LetterInfo],
    trials: Sequence[int],
) -> list[ExpectedRun]:
    cond = Condition(setup.condition)
    t1_sha, t23_sha = _input_shas(golds, items, letters)
    out = [
        ExpectedRun(
            g.letter_id,
            Task.T1_EXTRACTION,
            cond,
            setup.model,
            t,
            setup.model_version,
            setup.t1_prompt_sha256,
            t1_sha[g.letter_id],
        )
        for g in golds
        for t in trials
    ]
    for it in items:
        out += [
            ExpectedRun(
                it.item_id,
                Task.T2_CLASSIFICATION,
                cond,
                setup.model,
                t,
                setup.model_version,
                setup.t23_prompt_sha256,
                t23_sha[it.item_id],
            )
            for t in trials
        ]
    return out


def run_score(
    *,
    gold_version: str,
    split: str,
    model: str,
    model_version: str | None,
    condition: Condition,
    t1_prompt: str,
    t23_prompt: str,
    trials: int | None,
    headline: bool | None,
    gold_dir: Path,
    manifest_dir: Path,
    interim_dir: Path,
    catalog_dir: Path,
    runs_dir: Path,
    export: str,
    catalogs: Catalogs | None = None,
    n_resamples: int = N_RESAMPLES,
) -> str:
    """Load frozen gold and the run cache and render the report.

    Refuses: a dev report asked to be a headline; gold whose text hash differs from the committed
    extraction anchor; several model versions, parameter sets or output schemas among the
    records. Records that do not match an expected run (input hash of the current gold, trial id)
    are excluded and counted.
    """
    if split == "dev" and headline:
        raise ScoreError("a dev report is never a headline result; drop --headline")
    t1_tpl, t23_tpl = load_prompt(t1_prompt), load_prompt(t23_prompt)
    golds = load_gold(gold_version, split, gold_dir=gold_dir, manifest_dir=manifest_dir)
    committed = committed_text_hashes(manifest_dir, export)
    check_anchor(golds, committed)
    canonical = load_canonical(manifest_dir, interim_dir, export, {g.letter_id for g in golds})
    manifest = manifest_dir / f"openfda-crl-{export}.jsonl"
    family_of = {
        rec.letter_id: rec.family_id
        for rec in (
            LetterRecord.model_validate_json(x) for x in manifest.read_text("utf-8").splitlines()
        )
    }
    unknown = sorted(
        g.letter_id for g in golds if g.letter_id not in family_of or g.letter_id not in canonical
    )
    if unknown:
        raise ScoreError(f"gold letters without a manifest row or canonical text: {unknown[:3]}")
    letters = {
        g.letter_id: LetterInfo(
            canonical[g.letter_id].letter.text,
            canonical[g.letter_id].letter_date,
            family_of[g.letter_id],
        )
        for g in golds
    }
    cache = ResponseCache(runs_dir / "cache")
    records = list(cache.iter_records())
    gold_items = gold_item_index(golds, family_of)
    t1_sha, t23_sha = _input_shas(golds, gold_items, letters)
    wanted = None if trials is None else range(trials)
    t1_records, stale1 = select_current(
        records,
        inputs=t1_sha,
        trials=wanted,
        model=model,
        model_version=model_version,
        task=Task.T1_EXTRACTION,
        condition=condition,
        prompt_sha256=t1_tpl.sha256,
        item_ids={g.letter_id for g in golds},
    )
    t23_records, stale23 = select_current(
        records,
        inputs=t23_sha,
        trials=wanted,
        model=model,
        model_version=model_version,
        task=Task.T2_CLASSIFICATION,
        condition=condition,
        prompt_sha256=t23_tpl.sha256,
        item_ids={i.item_id for i in gold_items},
    )
    versions = sorted({r.key.model_version for r in (*t1_records, *t23_records)})
    if not versions:
        raise ScoreError(f"no cached records for model {model!r} on these gold items and prompts")
    if len(versions) > 1:
        raise ScoreError(f"T1 and T2+T3 records carry different model versions {versions}")
    digest = hashlib.sha256(
        "\n".join(f"{i} {h}" for i, h in sorted(committed.items())).encode()
    ).hexdigest()
    setup = ScoreSetup(
        gold_version=gold_version,
        split=split,
        model=model,
        model_version=versions[0],
        condition=condition.value,
        t1_prompt=t1_prompt,
        t1_prompt_sha256=t1_tpl.sha256,
        t23_prompt=t23_prompt,
        t23_prompt_sha256=t23_tpl.sha256,
        export=export,
        anchor_digest=digest,
        headline=split == "test" if headline is None else headline,
        excluded_stale=stale1 + stale23,
    )
    return render_score(
        setup,
        golds,
        letters,
        t1_records,
        t23_records,
        cache,
        catalogs or load_catalogs(manifest_dir, catalog_dir),
        expected_trials=trials,
        n_resamples=n_resamples,
    )
