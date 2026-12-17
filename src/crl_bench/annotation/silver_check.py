"""Silver-quality measurement report (D-024 item 3): aggregates and letter ids only.

Two non-expert reviewers (A1, A2) independently review the AI suggestions on the committed check
sample. Their imports measure the quality of the silver labels; they never change them. Deficiency
matching, precision/recall/F1 and primary-category agreement reuse ``compute_agreement`` (one-to-one
span matching at IoU >= 0.5); the silver file is passed as the "A1" side and the reviewer as the
"A2" side only to fit its alias check. No letter text, quote or reference text is read or written.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from crl_bench.annotation.silver import (
    AI_CHECK,
    AI_DISCLOSURE,
    HUMAN_CHECK,
    LABELS_LINE,
    LABELS_LINE_AI,
    SilverError,
)
from crl_bench.evaluation.agreement import (
    AgreementError,
    AgreementResult,
    compute_agreement,
    fmt_metric,
    match_spans,
)
from crl_bench.hashing import sha256_file
from crl_bench.schemas import GoldDeficiency, GoldLetter

REVIEWERS = HUMAN_CHECK


def check_aliases(check1: Sequence[GoldLetter], check2: Sequence[GoldLetter]) -> tuple[str, str]:
    """The reviewer aliases of the two check files: (A1, A2) for human reviewers, (AI1, AI2) for
    the blind AI re-annotators (D-024 amendment). Anything else, or a mix, is refused."""
    got = ({g.annotator for g in check1}, {g.annotator for g in check2})
    for want in (HUMAN_CHECK, AI_CHECK):
        if got == ({want[0]}, {want[1]}):
            return want
    raise SilverError(
        f"check files must hold A1 and A2 (human) or AI1 and AI2 (AI); got "
        f"{sorted(got[0])} and {sorted(got[1])}"
    )


def _norm(s: str) -> str:
    return " ".join(s.split()).casefold()


def _same(a: GoldDeficiency, b: GoldDeficiency) -> bool:
    """Identical in every reviewable field (reference ``origin`` and ``status`` are computed)."""

    def refs(d: GoldDeficiency) -> list[tuple[str, str]]:
        return sorted((_norm(r.text), r.source) for r in d.references)

    return (
        a.span == b.span
        and a.primary_category == b.primary_category
        and a.secondary_category == b.secondary_category
        and a.unreadable == b.unreadable
        and refs(a) == refs(b)
        and sorted((r.span.start, r.span.end) for r in a.fda_requests)
        == sorted((r.span.start, r.span.end) for r in b.fda_requests)
    )


def suggestion_counts(silver: GoldLetter, reviewer: GoldLetter) -> Counter[str]:
    """What the reviewer did to each silver suggestion: accepted (identical), edited (matched at
    IoU >= 0.5 but changed), deleted (no match), plus the reviewer's added items; for deficiencies
    (``d_``) and for FDA requests (``r_``; those of deleted or added deficiencies count as deleted
    or added)."""
    n: Counter[str] = Counter()
    sd, rd = silver.deficiencies, reviewer.deficiencies
    pairs = match_spans([d.span for d in sd], [d.span for d in rd])
    n["d_suggested"], n["d_final"] = len(sd), len(rd)
    for i, j, _ in pairs:
        n["d_accepted" if _same(sd[i], rd[j]) else "d_edited"] += 1
        a = [r.span for r in sd[i].fda_requests]
        b = [r.span for r in rd[j].fda_requests]
        rp = match_spans(a, b)
        n["r_accepted"] += sum(a[x] == b[y] for x, y, _ in rp)
        n["r_edited"] += sum(a[x] != b[y] for x, y, _ in rp)
        n["r_deleted"] += len(a) - len(rp)
        n["r_added"] += len(b) - len(rp)
    hit_s, hit_r = {i for i, _, _ in pairs}, {j for _, j, _ in pairs}
    n["d_deleted"] = len(sd) - len(pairs)
    n["d_added"] = len(rd) - len(pairs)
    n["r_deleted"] += sum(len(d.fda_requests) for i, d in enumerate(sd) if i not in hit_s)
    n["r_added"] += sum(len(d.fda_requests) for j, d in enumerate(rd) if j not in hit_r)
    n["r_suggested"] = sum(len(d.fda_requests) for d in sd)
    n["r_final"] = sum(len(d.fda_requests) for d in rd)
    n["abstain_differs"] = int(bool(silver.abstain_note) != bool(reviewer.abstain_note))
    return n


def _rate(num: int, den: int) -> str:
    return "n/a" if den == 0 else f"{num / den:.3f}"


def _index(rows: Sequence[GoldLetter], label: str, alias: str) -> dict[str, GoldLetter]:
    out: dict[str, GoldLetter] = {}
    for g in rows:
        if g.annotator != alias:
            raise SilverError(
                f"{label}: letter {g.letter_id} is annotated by {g.annotator}, not {alias}"
            )
        if g.letter_id in out:
            raise SilverError(f"{label}: letter {g.letter_id} appears twice")
        out[g.letter_id] = g
    return out


def _as(g: GoldLetter, alias: str) -> GoldLetter:
    return g.model_copy(update={"annotator": alias})


def _prf(n_ref: int, n_hyp: int, matched: int) -> tuple[str, str, str]:
    p = matched / n_hyp if n_hyp else None
    r = matched / n_ref if n_ref else None
    f = 2 * matched / (n_ref + n_hyp) if n_ref + n_hyp else None
    return fmt_metric(p), fmt_metric(r), fmt_metric(f)


def _sug_table(counts: Mapping[str, Counter[str]], total: Counter[str]) -> list[str]:
    lines = [
        "| unit | suggested | accepted | edited | deleted | added | accepted rate | edited rate "
        "| deleted rate | added per final item |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, p in (("deficiencies", "d_"), ("FDA requests", "r_")):
        s = total[f"{p}suggested"]
        lines.append(
            f"| {name} | {s} | {total[p + 'accepted']} | {total[p + 'edited']} | "
            f"{total[p + 'deleted']} | {total[p + 'added']} | {_rate(total[p + 'accepted'], s)} | "
            f"{_rate(total[p + 'edited'], s)} | {_rate(total[p + 'deleted'], s)} | "
            f"{_rate(total[p + 'added'], total[p + 'final'])} |"
        )
    lines += ["", "| letter | def. suggested | accepted | edited | deleted | added |"]
    lines.append("|---|---|---|---|---|---|")
    for lid, c in sorted(counts.items()):
        lines.append(
            f"| {lid} | {c['d_suggested']} | {c['d_accepted']} | {c['d_edited']} | "
            f"{c['d_deleted']} | {c['d_added']} |"
        )
    return lines


def _vs_silver(res: AgreementResult, who: str) -> list[str]:
    ex = res.extraction
    ref = ex.b_vs_a  # reviewer against silver: precision = matched / reviewer items
    p, r, f = _prf(ref.n_b, ref.n_a, ref.matched)  # silver against the reviewer as reference
    cl = res.classification
    k = cl.kappa
    rq = res.requests.prf
    rp, rr, rf = _prf(rq.n_b, rq.n_a, rq.matched)
    return [
        f"### Silver against {who}",
        "",
        f"- Deficiency level, {who} as the reference: silver items {ref.n_a}, {who} items "
        f"{ref.n_b}, matched {ref.matched}. Precision {p}, recall {r}, F1 {f}.",
        f"- Primary category on matched items: {k.n} compared (UNREADABLE pairs excluded: "
        f"{cl.n_excluded_unreadable}); raw agreement {fmt_metric(k.raw_agreement)}.",
        f"- FDA requests inside matched deficiencies, {who} as the reference: silver {rq.n_a}, "
        f"{who} {rq.n_b}, matched {rq.matched}. Precision {rp}, recall {rr}, F1 {rf}.",
        "",
    ]


def _head(ai: bool, who: tuple[str, str], want: set[str], shas: Mapping[str, str]) -> list[str]:
    inputs = [
        "## Inputs",
        "",
        f"- check sample: {len(want)} letters: " + ", ".join(sorted(want)),
        *[f"- sha256 {k}: `{v}`" for k, v in sorted(shas.items())],
        "",
    ]
    if ai:
        return [
            "# Silver label check: AI-to-AI agreement (D-024 amendment)",
            "",
            f"Labels: {LABELS_LINE_AI}. The silver labels are the final AI labels (after the "
            "multi-agent review). This report measures them; it changes none.",
            "",
            f"**{AI_DISCLOSURE}**",
            "",
            f"**The annotators are AI reviewers.** {who[0]} and {who[1]} are fresh AI agents that "
            "re-annotated the check letters independently from scratch, without access to the "
            "silver labels. This measures AI-to-AI agreement, not accuracy: no human and no "
            "expert checked any label.",
            "",
            "Text-free: letter ids, counts and rates only. Spans match one-to-one at character "
            "IoU >= 0.5 (the agreement code of D-001).",
            "",
            *inputs,
            "## How each AI reviewer's labels compare with silver",
            "",
            "`accepted`: identical to silver in span, categories, UNREADABLE, references and "
            "request spans. `edited`: matched but different. `deleted`: in silver, not found by "
            "the reviewer. `added`: the reviewer's own, not in silver. The reviewers were blind, "
            "so these counts are agreement, not review actions. Rates divide by the silver items, "
            "except `added per final item`, which divides by the reviewer's final items.",
            "",
        ]
    return [
        "# Silver label check (D-024)",
        "",
        f"Labels: {LABELS_LINE}. The silver labels are the claude-assist-v1 suggestions exactly "
        "as merged into the assisted task file. This report measures them; it changes none.",
        "",
        "**The reviewers are non-expert human reviewers.** Neither A1 nor A2 has regulatory "
        "domain knowledge and no outside expert was available. Agreement of silver with a "
        "reviewer is evidence of consistency with a careful non-expert reading, not of "
        "regulatory correctness.",
        "",
        "Text-free: letter ids, counts and rates only. Spans match one-to-one at character "
        "IoU >= 0.5 (the agreement code of D-001).",
        "",
        *inputs,
        "## What each reviewer did to the AI suggestions",
        "",
        "`accepted`: identical in span, categories, UNREADABLE, references and request spans. "
        "`edited`: matched but changed. `deleted`: suggested, not kept. `added`: the reviewer's "
        "own. Rates divide by the suggestions shown, except `added per final item`, which "
        "divides by the reviewer's final items.",
        "",
    ]


def check_report(
    silver: Sequence[GoldLetter],
    check1: Sequence[GoldLetter],
    check2: Sequence[GoldLetter],
    *,
    check_ids: Sequence[str],
    family_of: Mapping[str, str],
    shas: Mapping[str, str],
) -> str:
    """The text-free measurement report; refuses unless both reviewers cover the whole check
    sample and the silver file holds every check letter. The wording follows the reviewer
    aliases: A1/A2 are non-expert humans, AI1/AI2 are blind AI agents (never called human)."""
    want = set(check_ids)
    who = check_aliases(check1, check2)
    ai = who == AI_CHECK
    sv = _index(silver, "silver", "SILVER")
    rev = {who[0]: _index(check1, who[0], who[0]), who[1]: _index(check2, who[1], who[1])}
    miss = sorted(want - sv.keys())
    if miss:
        raise SilverError(f"silver is missing check letters {miss}")
    for name, rows in rev.items():
        if set(rows) != want:
            raise SilverError(
                f"{name} must hold exactly the check sample; missing {sorted(want - rows.keys())}, "
                f"not on the list {sorted(rows.keys() - want)}"
            )
    sil = [sv[i] for i in sorted(want)]
    out = _head(ai, who, want, shas)
    counts: dict[str, dict[str, Counter[str]]] = {}
    for name in who:
        counts[name] = {i: suggestion_counts(sv[i], rev[name][i]) for i in sorted(want)}
        total: Counter[str] = Counter()
        for c in counts[name].values():
            total.update(c)
        out += [f"### {name}", "", *_sug_table(counts[name], total), ""]
    out += [
        "## Agreement of silver with each AI annotator"
        if ai
        else "## Silver quality against each reviewer",
        "",
    ]
    try:
        for name in who:
            res = compute_agreement(
                [_as(g, "A1") for g in sil],
                [_as(rev[name][i], "A2") for i in sorted(want)],
                family_of,
                n_resamples=2,
            )
            out += _vs_silver(res, name)
        pair = compute_agreement(
            [_as(rev[who[0]][i], "A1") for i in sorted(want)],
            [_as(rev[who[1]][i], "A2") for i in sorted(want)],
            family_of,
            n_resamples=2,
        )
    except AgreementError as exc:
        raise SilverError(f"agreement could not be computed: {exc}") from exc
    ex, cl = pair.extraction.b_vs_a, pair.classification
    out += [
        f"## {who[0]} against {who[1]} on the check sample",
        "",
        (
            "Both are blind AI annotators of the same model family, so their errors are "
            "correlated. This is AI-to-AI agreement, not accuracy."
            if ai
            else "Both reviewed the same AI suggestions, so this is not independent annotation."
        ),
        "",
        f"- Deficiency level: {who[0]} items {ex.n_a}, {who[1]} items {ex.n_b}, matched "
        f"{ex.matched}; {who[1]} against {who[0]}: precision {fmt_metric(ex.precision)}, recall "
        f"{fmt_metric(ex.recall)}, F1 {fmt_metric(ex.f1)}.",
        f"- Primary category on matched items: {cl.kappa.n} compared (UNREADABLE pairs excluded: "
        f"{cl.n_excluded_unreadable}); raw agreement "
        f"{fmt_metric(cl.kappa.raw_agreement)}; Cohen's kappa {fmt_metric(cl.kappa.kappa)}"
        + ("" if cl.kappa.reason is None else f" ({cl.kappa.reason})")
        + ".",
        f"- FDA requests inside matched deficiencies: {who[0]} {pair.requests.prf.n_a}, "
        f"{who[1]} {pair.requests.prf.n_b}, matched {pair.requests.prf.matched}; "
        f"F1 {fmt_metric(pair.requests.prf.f1)}.",
        "",
        "## Caveats",
        "",
    ]
    if ai:
        out += [
            "- AI-only labels: no human validation (D-024 amendment).",
            "- The reviewers and annotators are the same model family as the labeler, so their "
            "errors are correlated and agreement overstates accuracy.",
            "- The evaluated models (Qwen2.5-14B, Mistral-Small-24B) are not Claude.",
        ]
    else:
        out += [
            "- The reviewers are non-experts; no expert reviewed any label (D-024).",
            "- Both reviewers saw the AI suggestions, which anchors them toward accepting. "
            "Acceptance rates therefore overstate quality relative to independent annotation.",
        ]
    out += [
        f"- The sample is {len(want)} letters. Rates are descriptive; no confidence interval is "
        "claimed and no threshold is tested.",
        "- Full double annotation and its agreement milestones (M1 pilot kappa, M2 kappa on the "
        "double list) are dropped (D-024 item 7). The kappa above is descriptive only.",
        "- The check changes no silver label: no correction is applied (D-024 item 2).",
        "",
    ]
    return "\n".join(out)


def input_shas(paths: Mapping[str, Path]) -> dict[str, str]:
    return {k: sha256_file(p) for k, p in paths.items()}
