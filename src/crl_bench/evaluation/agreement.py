"""Inter-annotator agreement between two annotators' pre-adjudication gold letters (D-001).

Agreement is reported separately for extraction (span matching), classification (Cohen's kappa on
the primary category of matched deficiencies), UNREADABLE flags, guidance references (Jaccard of
resolved target sets) and FDA requests (span matching inside matched deficiencies).

Conventions, fixed so the numbers in the paper are reproducible:

- Matching is one-to-one by character IoU >= 0.5 (exact, with ``Fraction``), assigned greedily by
  descending IoU; ties go to the earlier A1 start, then the earlier A2 start, then list order.
- Only letters annotated by both annotators count. Pooling is over matched items (micro).
- Confidence intervals come from a cluster bootstrap over application families (D-006): families
  are drawn with replacement, every letter of a drawn family comes along, percentile method
  (linear interpolation, like numpy's default), fixed seed. A resample whose statistic is
  undefined (e.g. a single category) is skipped and counted.
- An undefined statistic is ``None``, never 0 and never NaN.
- No letter text or quote is read or written here, only offsets, labels and ids.
"""

from __future__ import annotations

import hashlib
import math
import random
import statistics
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from crl_bench.schemas import (
    Category,
    CharSpan,
    CitationStatus,
    GoldDeficiency,
    GoldLetter,
    GoldReference,
)

IOU_THRESHOLD = Fraction(1, 2)
N_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261010
M1_THRESHOLD = 0.5  # pilot
M2_THRESHOLD = 0.6  # full double-annotated set


class AgreementError(ValueError):
    """The two inputs cannot be compared (duplicate letters, hash mismatch, unknown family)."""


# --- span matching -------------------------------------------------------------------------


def iou(a: CharSpan, b: CharSpan) -> Fraction:
    """Character IoU of two half-open spans, exact. Two empty spans have IoU 0."""
    inter = min(a.end, b.end) - max(a.start, b.start)
    union = max(a.end, b.end) - min(a.start, b.start)
    if inter <= 0 or union <= 0:
        return Fraction(0)
    return Fraction(inter, union)


def match_spans(a: Sequence[CharSpan], b: Sequence[CharSpan]) -> list[tuple[int, int, Fraction]]:
    """One-to-one matching of ``a`` against ``b`` with IoU >= 0.5, as sorted ``(i, j, iou)``."""
    cands = []
    for i, sa in enumerate(a):
        for j, sb in enumerate(b):
            v = iou(sa, sb)
            if v >= IOU_THRESHOLD:
                cands.append((-v, sa.start, sb.start, i, j))
    cands.sort()
    used_a: set[int] = set()
    used_b: set[int] = set()
    out: list[tuple[int, int, Fraction]] = []
    for neg, _, _, i, j in cands:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        out.append((i, j, -neg))
    return sorted(out)


# --- kappa ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Kappa:
    n: int
    raw_agreement: float | None  # None when n == 0
    expected: float | None
    kappa: float | None  # None when undefined
    reason: str | None  # why kappa is undefined


def cohen_kappa[T](pairs: Sequence[tuple[T, T]]) -> Kappa:
    """Cohen's unweighted kappa for two raters. Undefined for n < 2 or when chance agreement is 1
    (both raters used one and the same single category)."""
    n = len(pairs)
    if n == 0:
        return Kappa(0, None, None, None, "no pairs")
    r1 = Counter(a for a, _ in pairs)
    r2 = Counter(b for _, b in pairs)
    po = sum(1 for a, b in pairs if a == b) / n
    pe = sum(r1[k] * r2[k] for k in r1.keys() & r2.keys()) / (n * n)
    if n < 2:
        return Kappa(n, po, pe, None, "fewer than 2 pairs")
    if pe >= 1.0:
        return Kappa(n, po, pe, None, "a single category: chance agreement is 1")
    return Kappa(n, po, pe, (po - pe) / (1 - pe), None)


# --- cluster bootstrap ---------------------------------------------------------------------


@dataclass(frozen=True)
class BootstrapCI:
    lo: float | None
    hi: float | None
    n_resamples: int
    n_defined: int  # resamples whose statistic was defined
    n_clusters: int = 0  # families drawn from


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """``q`` in [0, 100], linear interpolation between order statistics (numpy default)."""
    pos = (len(sorted_values) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def resample_families(keys: Sequence[str], rng: random.Random) -> list[str]:
    """One bootstrap draw: ``len(keys)`` families with replacement."""
    return [keys[rng.randrange(len(keys))] for _ in keys]


def cluster_bootstrap[T](
    clusters: Mapping[str, Sequence[T]],
    stat: Callable[[list[T]], float | None],
    *,
    n_resamples: int = N_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> BootstrapCI:
    """Percentile 95% CI of ``stat`` over families. ``clusters`` maps family id to the items of
    all its letters (possibly none); a drawn family contributes all of its items, every time."""
    keys = sorted(clusters)
    if len(keys) < 2:  # one family has one possible resample: no interval
        return BootstrapCI(None, None, n_resamples, 0, len(keys))
    rng = random.Random(seed)  # noqa: S311  (reproducible resampling, not security)
    values: list[float] = []
    for _ in range(n_resamples if keys else 0):
        sample = [x for k in resample_families(keys, rng) for x in clusters[k]]
        v = stat(sample)
        if v is not None:
            values.append(v)
    if not values:
        return BootstrapCI(None, None, n_resamples, 0, len(keys))
    values.sort()
    return BootstrapCI(
        percentile(values, 2.5), percentile(values, 97.5), n_resamples, len(values), len(keys)
    )


# --- result types --------------------------------------------------------------------------


@dataclass(frozen=True)
class PRF:
    """Precision, recall and F1 of annotator B against annotator A (A is the reference)."""

    n_a: int
    n_b: int
    matched: int
    precision: float | None
    recall: float | None
    f1: float | None


@dataclass(frozen=True)
class ExtractionAgreement:
    b_vs_a: PRF  # A2 against A1
    a_vs_b: PRF  # A1 against A2
    symmetric_f1: float | None  # mean of the two F1s (equal under one-to-one matching)
    ious: list[float]  # one per matched pair, sorted
    iou_bins: dict[str, int]
    iou_summary: dict[str, float]  # min, p25, median, p75, max, mean (empty when no pairs)


@dataclass(frozen=True)
class ClassificationAgreement:
    n_matched: int
    n_excluded_unreadable: int
    kappa: Kappa
    ci: BootstrapCI
    categories: list[str]  # observed, in codebook order
    confusion: dict[str, dict[str, int]]  # [A1 label][A2 label]
    support_a1: dict[str, int]
    support_a2: dict[str, int]


@dataclass(frozen=True)
class UnreadableAgreement:
    n: int
    both: int
    only_a1: int
    only_a2: int
    neither: int
    kappa: Kappa


@dataclass(frozen=True)
class JaccardAgreement:
    name: str
    n_pairs: int
    n_both_empty: int
    mean_all: float | None  # all matched pairs; two empty sets agree (Jaccard 1)
    ci_all: BootstrapCI
    mean_nonempty: float | None  # pairs where at least one annotator has a target
    ci_nonempty: BootstrapCI


@dataclass(frozen=True)
class RequestAgreement:
    n_matched_deficiencies: int
    prf: PRF  # A2 requests against A1


@dataclass(frozen=True)
class Disagreement:
    kind: str  # unmatched_a1 | unmatched_a2 | category | unreadable
    item_a1: str | None
    item_a2: str | None
    detail: str = ""


@dataclass(frozen=True)
class AgreementResult:
    letters_both: list[str]
    only_a1: list[str]
    only_a2: list[str]
    n_families: int
    abstain_both: list[str]
    abstain_only_a1: list[str]
    abstain_only_a2: list[str]
    extraction: ExtractionAgreement
    classification: ClassificationAgreement
    unreadable: UnreadableAgreement
    references: list[JaccardAgreement]
    requests: RequestAgreement
    disagreements: list[Disagreement] = field(default_factory=list)
    n_resamples: int = N_RESAMPLES
    seed: int = BOOTSTRAP_SEED


# --- computation ---------------------------------------------------------------------------


def _prf(n_a: int, n_b: int, matched: int) -> PRF:
    p = matched / n_b if n_b else None
    r = matched / n_a if n_a else None
    f = 2 * matched / (n_a + n_b) if n_a + n_b else None
    return PRF(n_a, n_b, matched, p, r, f)


def _swap(prf: PRF) -> PRF:
    return _prf(prf.n_b, prf.n_a, prf.matched)


@dataclass(frozen=True)
class _Matched:
    letter_id: str
    family: str
    i1: int
    i2: int
    d1: GoldDeficiency
    d2: GoldDeficiency
    iou: Fraction

    @property
    def item1(self) -> str:
        return f"{self.letter_id}#d{self.i1 + 1}"

    @property
    def item2(self) -> str:
        return f"{self.letter_id}#d{self.i2 + 1}"


def _index(letters: Sequence[GoldLetter], alias: str) -> dict[str, GoldLetter]:
    out: dict[str, GoldLetter] = {}
    for g in letters:
        if g.annotator != alias:
            raise AgreementError(
                f"letter {g.letter_id}: annotator is {g.annotator}, but this file must hold {alias}"
            )
        if g.letter_id in out:
            raise AgreementError(f"letter {g.letter_id} appears twice in the {alias} file")
        out[g.letter_id] = g
    return out


def _iou_summary(ious: list[float]) -> dict[str, float]:
    if not ious:
        return {}
    return {
        "min": ious[0],
        "p25": percentile(ious, 25),
        "median": percentile(ious, 50),
        "p75": percentile(ious, 75),
        "max": ious[-1],
        "mean": statistics.fmean(ious),
    }


_IOU_BINS = ("[0.5, 0.6)", "[0.6, 0.7)", "[0.7, 0.8)", "[0.8, 0.9)", "[0.9, 1.0)", "1.0")


def _iou_bins(values: Sequence[Fraction]) -> dict[str, int]:
    out = dict.fromkeys(_IOU_BINS, 0)
    for v in values:
        out["1.0" if v == 1 else _IOU_BINS[min(int(v * 10) - 5, 4)]] += 1
    return out


def _targets(d: GoldDeficiency, keep: Callable[[GoldReference], bool]) -> frozenset[str]:
    """Union of the resolved targets of the references that pass ``keep``. Ambiguous and
    unresolved references have no resolved target and contribute nothing."""
    return frozenset(
        t
        for r in d.references
        if r.status is CitationStatus.RESOLVED and keep(r)
        for t in r.targets
    )


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


_JaccardItem = tuple[float, bool]  # (jaccard, both sets empty)


def _mean_all(items: list[_JaccardItem]) -> float | None:
    return statistics.fmean(v for v, _ in items) if items else None


def _mean_nonempty(items: list[_JaccardItem]) -> float | None:
    vals = [v for v, empty in items if not empty]
    return statistics.fmean(vals) if vals else None


def compute_agreement(
    a1: Sequence[GoldLetter],
    a2: Sequence[GoldLetter],
    family_of: Mapping[str, str],
    *,
    n_resamples: int = N_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> AgreementResult:
    """Agreement of ``a2`` against ``a1`` over the letters both annotated."""
    g1, g2 = _index(a1, "A1"), _index(a2, "A2")
    both = sorted(g1.keys() & g2.keys())
    for lid in both:
        if g1[lid].text_sha256 != g2[lid].text_sha256:
            raise AgreementError(f"letter {lid}: the annotators labeled different text (sha256)")
        if lid not in family_of:
            raise AgreementError(f"letter {lid} is not in the letters manifest (no family_id)")
    families = sorted({family_of[lid] for lid in both})

    matched: list[_Matched] = []
    dis: list[Disagreement] = []
    n1 = n2 = 0
    for lid in both:
        d1, d2 = g1[lid].deficiencies, g2[lid].deficiencies
        n1, n2 = n1 + len(d1), n2 + len(d2)
        pairs = match_spans([d.span for d in d1], [d.span for d in d2])
        for i, j, v in pairs:
            matched.append(_Matched(lid, family_of[lid], i, j, d1[i], d2[j], v))
        hit1, hit2 = {i for i, _, _ in pairs}, {j for _, j, _ in pairs}
        dis += [
            Disagreement("unmatched_a1", f"{lid}#d{i + 1}", None)
            for i in range(len(d1))
            if i not in hit1
        ]
        dis += [
            Disagreement("unmatched_a2", None, f"{lid}#d{j + 1}")
            for j in range(len(d2))
            if j not in hit2
        ]

    # extraction
    ious_exact = sorted(m.iou for m in matched)
    ious = [float(v) for v in ious_exact]
    b_vs_a = _prf(n1, n2, len(matched))
    extraction = ExtractionAgreement(
        b_vs_a=b_vs_a,
        a_vs_b=_swap(b_vs_a),
        symmetric_f1=b_vs_a.f1,
        ious=ious,
        iou_bins=_iou_bins(ious_exact),
        iou_summary=_iou_summary(ious),
    )

    # classification (pre-adjudication labels; UNREADABLE pairs excluded)
    eligible = [m for m in matched if not (m.d1.unreadable or m.d2.unreadable)]
    cat_clusters: dict[str, list[tuple[str, str]]] = {f: [] for f in families}
    for m in eligible:
        cat_clusters[m.family].append((m.d1.primary_category.value, m.d2.primary_category.value))
        if m.d1.primary_category != m.d2.primary_category:
            dis.append(
                Disagreement(
                    "category",
                    m.item1,
                    m.item2,
                    f"{m.d1.primary_category.value} / {m.d2.primary_category.value}",
                )
            )
    label_pairs = [p for ps in cat_clusters.values() for p in ps]
    observed: set[str] = {x for p in label_pairs for x in p}
    cats: list[str] = [c.value for c in Category if c.value in observed]
    confusion: dict[str, dict[str, int]] = {a: dict.fromkeys(cats, 0) for a in cats}
    for a, b in label_pairs:
        confusion[a][b] += 1
    classification = ClassificationAgreement(
        n_matched=len(matched),
        n_excluded_unreadable=len(matched) - len(eligible),
        kappa=cohen_kappa(label_pairs),
        ci=cluster_bootstrap(
            cat_clusters,
            lambda xs: cohen_kappa(xs).kappa,
            n_resamples=n_resamples,
            seed=seed,
        ),
        categories=cats,
        confusion=confusion,
        support_a1={c: sum(confusion[c].values()) for c in cats},
        support_a2={c: sum(confusion[a][c] for a in cats) for c in cats},
    )

    # UNREADABLE flag over all matched pairs
    flags = [(m.d1.unreadable, m.d2.unreadable) for m in matched]
    unreadable = UnreadableAgreement(
        n=len(flags),
        both=sum(1 for a, b in flags if a and b),
        only_a1=sum(1 for a, b in flags if a and not b),
        only_a2=sum(1 for a, b in flags if b and not a),
        neither=sum(1 for a, b in flags if not a and not b),
        kappa=cohen_kappa(flags),
    )
    dis += [
        Disagreement("unreadable", m.item1, m.item2, f"A1={m.d1.unreadable} A2={m.d2.unreadable}")
        for m in matched
        if m.d1.unreadable != m.d2.unreadable
    ]

    # guidance references
    subsets: list[tuple[str, Callable[[GoldReference], bool]]] = [
        ("all references", lambda r: True),
        ("origin = annotator_added (each side filtered)", lambda r: r.origin == "annotator_added"),
        (
            "source = annotator_chosen (each side filtered)",
            lambda r: r.source == "annotator_chosen",
        ),
    ]
    references = []
    for name, keep in subsets:
        clusters: dict[str, list[_JaccardItem]] = {f: [] for f in families}
        for m in matched:
            s1, s2 = _targets(m.d1, keep), _targets(m.d2, keep)
            clusters[m.family].append((_jaccard(s1, s2), not s1 and not s2))
        items = [x for xs in clusters.values() for x in xs]
        references.append(
            JaccardAgreement(
                name=name,
                n_pairs=len(items),
                n_both_empty=sum(1 for _, e in items if e),
                mean_all=_mean_all(items),
                ci_all=cluster_bootstrap(clusters, _mean_all, n_resamples=n_resamples, seed=seed),
                mean_nonempty=_mean_nonempty(items),
                ci_nonempty=cluster_bootstrap(
                    clusters, _mean_nonempty, n_resamples=n_resamples, seed=seed
                ),
            )
        )

    # FDA requests inside matched deficiencies
    r1 = r2 = rm = 0
    for m in matched:
        q1 = [r.span for r in m.d1.fda_requests]
        q2 = [r.span for r in m.d2.fda_requests]
        r1, r2, rm = r1 + len(q1), r2 + len(q2), rm + len(match_spans(q1, q2))
    requests = RequestAgreement(len(matched), _prf(r1, r2, rm))

    ab1 = {lid for lid in both if g1[lid].abstain_note}
    ab2 = {lid for lid in both if g2[lid].abstain_note}
    return AgreementResult(
        letters_both=both,
        only_a1=sorted(g1.keys() - g2.keys()),
        only_a2=sorted(g2.keys() - g1.keys()),
        n_families=len(families),
        abstain_both=sorted(ab1 & ab2),
        abstain_only_a1=sorted(ab1 - ab2),
        abstain_only_a2=sorted(ab2 - ab1),
        extraction=extraction,
        classification=classification,
        unreadable=unreadable,
        references=references,
        requests=requests,
        disagreements=dis,
        n_resamples=n_resamples,
        seed=seed,
    )


# --- milestones and report -----------------------------------------------------------------


def milestone(kappa: float | None, threshold: float) -> str:
    if kappa is None:
        return "FAIL (kappa undefined)"
    # Float noise must not fail a bar that is met exactly: 0.5999999999999999 against 0.6 passes.
    # A genuine shortfall (0.5996, printed as 0.600) still fails.
    met = kappa >= threshold or math.isclose(kappa, threshold, rel_tol=0.0, abs_tol=1e-9)
    return "PASS" if met else "FAIL"


def fmt_metric(x: float | None, digits: int = 3) -> str:
    return "undefined" if x is None else f"{x:.{digits}f}"


FEW_CLUSTERS = 10
SKIP_WARN = 0.05


def fmt_ci(ci: BootstrapCI) -> str:
    warn = ""
    if ci.n_clusters < FEW_CLUSTERS:
        unit = "family" if ci.n_clusters == 1 else "families"
        warn += f" \u26a0 few clusters ({ci.n_clusters} {unit}): CI unreliable"
    if ci.lo is None or ci.hi is None:
        why = (
            "fewer than 2 families"
            if ci.n_clusters < 2
            else f"no defined resamples of {ci.n_resamples}"
        )
        return f"undefined ({why}){warn}"
    skipped = 1 - ci.n_defined / ci.n_resamples
    if skipped > SKIP_WARN:
        warn += f" \u26a0 {skipped:.0%} resamples undefined \u2014 CI conditional/unreliable"
    return (
        f"[{ci.lo:.3f}, {ci.hi:.3f}] ({ci.n_defined} of {ci.n_resamples} resamples defined){warn}"
    )


def kappa_summary(res: AgreementResult) -> str:
    """\u03ba on N pairs (A1 n1 / A2 n2 deficiencies; extraction F1 x; k excluded UNREADABLE)."""
    cl, p = res.classification, res.extraction.b_vs_a
    return (
        f"\u03ba={fmt_metric(cl.kappa.kappa)} on {cl.kappa.n} pairs "
        f"(A1 {p.n_a} / A2 {p.n_b} deficiencies; "
        f"extraction F1 {fmt_metric(p.f1)}; {cl.n_excluded_unreadable} excluded UNREADABLE)"
    )


def render_disagreements(res: AgreementResult, tag: str = "") -> str:
    """Per-item adjudication list (ids and labels only). Kept out of git by default."""
    out = [f"# Disagreements for adjudication{f': {tag}' if tag else ''}", ""]
    if res.disagreements:
        out += ["| Kind | A1 item | A2 item | Detail |", "|---|---|---|---|"]
        out += [
            f"| {d.kind} | {d.item_a1 or ''} | {d.item_a2 or ''} | {d.detail} |"
            for d in res.disagreements
        ]
    else:
        out.append("none")
    return "\n".join(out) + "\n"


def _ids(ids: Sequence[str]) -> str:
    return ", ".join(f"`{i}`" for i in ids) if ids else "none"


def _prf_rows(name: str, p: PRF) -> str:
    return (
        f"| {name} | {p.n_a} | {p.n_b} | {p.matched} | {fmt_metric(p.precision)} "
        f"| {fmt_metric(p.recall)} "
        f"| {fmt_metric(p.f1)} |"
    )


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_agreement_report(
    res: AgreementResult, *, round_name: str, sha_a1: str, sha_a2: str, tag: str = ""
) -> str:
    """Markdown report: aggregates, labels and ids only. No text, no quotes, no timestamps."""
    cl, ex = res.classification, res.extraction
    kinds = ("unmatched_a1", "unmatched_a2", "category", "unreadable")
    k = cl.kappa.kappa
    applies = "M1 (pilot, kappa >= 0.5)" if round_name == "pilot" else "M2 (full, kappa >= 0.6)"
    m1, m2 = milestone(k, M1_THRESHOLD), milestone(k, M2_THRESHOLD)
    mark1 = "applies to this round" if round_name == "pilot" else "informational, full set uses M2"
    mark2 = "applies to this round" if round_name == "main" else "informational, pilot uses M1"
    out = [
        f"# Inter-annotator agreement{f': {tag}' if tag else ''}",
        "",
        "Pre-adjudication labels (codebook protocols/annotation.md section 5, D-001). Aggregates",
        "and ids only: no letter text, no quotes.",
        "",
        f"- Round: `{round_name}`. Applicable milestone: **{applies}**.",
        f"- A1 file sha256: `{sha_a1}`",
        f"- A2 file sha256: `{sha_a2}`",
        f"- Bootstrap: {res.n_resamples} resamples over {res.n_families} families (D-006), "
        f"seed {res.seed}, percentile method, 95% CI. Resamples whose statistic is undefined are "
        "excluded from the interval and counted.",
        "",
        "## Letters",
        "",
        f"- Annotated by both ({len(res.letters_both)}): {_ids(res.letters_both)}",
        f"- Only in A1 file ({len(res.only_a1)}, not counted): {_ids(res.only_a1)}",
        f"- Only in A2 file ({len(res.only_a2)}, not counted): {_ids(res.only_a2)}",
        f"- Abstained by both: {_ids(res.abstain_both)}; only A1: {_ids(res.abstain_only_a1)}; "
        f"only A2: {_ids(res.abstain_only_a2)}",
        "",
        "## Milestones (classification kappa)",
        "",
        f"- {kappa_summary(res)}, 95% CI {fmt_ci(cl.ci)}",
        f"- M1 (pilot, kappa >= {M1_THRESHOLD}): **{m1}** ({mark1})",
        f"- M2 (full, kappa >= {M2_THRESHOLD}): **{m2}** ({mark2})",
        "",
        "## Extraction (span matching)",
        "",
        "One-to-one matching, character IoU >= 0.5, greedy by descending IoU (ties: earlier start)",
        "Pooled over letters. A is the reference annotator.",
        "",
        "| Direction | n reference | n compared | matched | precision | recall | F1 |",
        "|---|---|---|---|---|---|---|",
        _prf_rows("A2 against A1", ex.b_vs_a),
        _prf_rows("A1 against A2", ex.a_vs_b),
        "",
        f"Symmetric F1: {fmt_metric(ex.symmetric_f1)} "
        "(the two F1s are equal under one-to-one matching).",
        "",
        f"IoU of the {len(ex.ious)} matched pairs:",
        "",
        "| Bin | Pairs |",
        "|---|---|",
        *[f"| {b} | {n} |" for b, n in ex.iou_bins.items()],
        "",
        "Summary: "
        + (", ".join(f"{k_} {v:.3f}" for k_, v in ex.iou_summary.items()) or "no matched pairs"),
        "",
        "## Classification (primary category of matched deficiencies)",
        "",
        f"- Matched deficiencies: {cl.n_matched}",
        f"- Excluded (either annotator marked UNREADABLE): {cl.n_excluded_unreadable}",
        f"- Pairs analyzed: {cl.kappa.n}",
        f"- Raw agreement: {fmt_metric(cl.kappa.raw_agreement)}",
        f"- Expected (chance) agreement: {fmt_metric(cl.kappa.expected)}",
        f"- Cohen's kappa: {fmt_metric(k)}" + (f" ({cl.kappa.reason})" if cl.kappa.reason else ""),
        f"- 95% CI (cluster bootstrap over families): {fmt_ci(cl.ci)}",
        "",
    ]
    if cl.categories:
        out += [
            "Confusion matrix (rows A1, columns A2):",
            "",
            "| A1 \\ A2 | " + " | ".join(cl.categories) + " | support A1 |",
            "|---|" + "---|" * (len(cl.categories) + 1),
            *[
                f"| {a} | "
                + " | ".join(str(cl.confusion[a][b]) for b in cl.categories)
                + f" | {cl.support_a1[a]} |"
                for a in cl.categories
            ],
            "| support A2 | "
            + " | ".join(str(cl.support_a2[c]) for c in cl.categories)
            + f" | {cl.kappa.n} |",
            "",
        ]
    u = res.unreadable
    out += [
        "## UNREADABLE flag (all matched pairs)",
        "",
        f"- Pairs: {u.n}; both flagged {u.both}; only A1 {u.only_a1}; only A2 {u.only_a2}; "
        f"neither {u.neither}",
        f"- Raw agreement: {fmt_metric(u.kappa.raw_agreement)}",
        f"- Cohen's kappa: {fmt_metric(u.kappa.kappa)}"
        + (f" ({u.kappa.reason})" if u.kappa.reason else ""),
        "",
        "## Guidance references (Jaccard of resolved target sets per matched deficiency)",
        "",
        "Targets of references whose status is `resolved`. Headline: mean over pairs where at",
        "least one annotator has a target. The all-pairs column counts two empty sets as agreeing",
        "(Jaccard 1) and is inflated by pairs with no references.",
        "",
        "| Reference set | pairs | both empty | mean (non-empty) | 95% CI | mean (all pairs) "
        "| 95% CI |",
        "|---|---|---|---|---|---|---|",
        *[
            f"| {j.name} | {j.n_pairs} | {j.n_both_empty} | {fmt_metric(j.mean_nonempty)} "
            f"| {fmt_ci(j.ci_nonempty)} | {fmt_metric(j.mean_all)} | {fmt_ci(j.ci_all)} |"
            for j in res.references
        ],
        "",
        "Each side filtered: the restricted sets keep only that side's references with the given",
        "origin or source. A target one annotator added by hand but the other accepted from a",
        "prediction therefore scores as a disagreement in the annotator_added set (an artefact of",
        "origin, not of judgement).",
        "",
        "Note: agreement compares exact resolved targets; hierarchical CFR part/section and ICH",
        "code-level matching apply only in scoring (Task 5).",
        "",
        "## FDA requests (D-010 request coverage)",
        "",
        f"Request spans inside the {res.requests.n_matched_deficiencies} matched deficiencies,",
        "one-to-one by IoU >= 0.5. A1 is the reference.",
        "",
        "| Direction | n reference | n compared | matched | precision | recall | F1 |",
        "|---|---|---|---|---|---|---|",
        _prf_rows("A2 against A1", res.requests.prf),
        "",
        "## Disagreements for adjudication",
        "",
        "Per-item list is written to a separate git-ignored file (`--disagreements-out`). Counts:",
        "",
        *[f"- {kind}: {sum(1 for d in res.disagreements if d.kind == kind)}" for kind in kinds],
    ]
    return "\n".join(out) + "\n"
