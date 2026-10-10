"""T1 scoring: match predicted deficiency quotes to gold spans (PR 4 I7 hardening).

Scoring follows codebook v1.3 E4: whole page-furniture lines are not part of a deficiency, so
they are removed from both the gold span and the located prediction before anything is compared.

1. Every predicted quote is located in the letter with the quote matcher
   (``crl_bench.evaluation.quotes``). Tiers 1, 2 and 2h count as verbatim. A tier-3 near-verbatim
   match with a span also takes part in matching but is reported with its tier and flags, so a
   caller can separate it. A quote without a tier (0) cannot be located: it is an unmatched false
   positive.
2. A (gold, prediction) pair is a candidate when the character IoU of the two furniture-free
   spans is at least ``IOU_THRESHOLD`` and each is at most ``MAX_LENGTH_RATIO`` times as long as
   the other (prediction >= gold/3 and <= 3x gold, in characters). The lower bound stops a short
   fragment from matching a long gold item; the upper bound stops a whole-letter quote from
   matching everything (IoU alone already rejects both, the bound states the intent).
3. Candidates are assigned one-to-one, greedily by descending IoU (ties: lower gold index, then
   lower prediction index), so merged or split items are penalized.

An empty gold and an empty prediction list score 1.0 (a correct "nothing to extract").
Otherwise precision is matched/predictions and recall is matched/gold, each 0.0 over an empty
denominator.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Protocol

from crl_bench.evaluation.quotes import furniture_ranges, match_quote
from crl_bench.schemas import GoldDeficiency

IOU_THRESHOLD: Final = 0.5
MAX_LENGTH_RATIO: Final = 3

Intervals = list[tuple[int, int]]


class _HasQuote(Protocol):
    @property
    def quote(self) -> str: ...


@dataclass(frozen=True)
class MatchedPair:
    gold_idx: int  # 0-based position in the gold list
    pred_idx: int  # 0-based position in the predictions
    iou: float
    tier: str  # quote tier of the prediction: "1", "2", "2h" or "3"
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class T1Match:
    precision: float
    recall: float
    f1: float
    matched: list[MatchedPair]
    unmatched_gold: list[int]
    unmatched_pred: list[int]
    pred_tiers: list[str]  # the quote tier of every prediction ("0" = not located)

    @property
    def tier3_matches(self) -> list[MatchedPair]:
        """Matches that rest on a near-verbatim (tier 3) location; not verbatim quotes."""
        return [m for m in self.matched if m.tier == "3"]


def _subtract(start: int, end: int, cuts: Intervals) -> Intervals:
    """``[start, end)`` minus the (sorted, disjoint) ``cuts``."""
    out: Intervals = []
    pos = start
    for a, b in cuts:
        if b <= pos or a >= end:
            continue
        if a > pos:
            out.append((pos, a))
        pos = max(pos, b)
    if pos < end:
        out.append((pos, end))
    return out


def _size(intervals: Intervals) -> int:
    return sum(b - a for a, b in intervals)


def _intersection(x: Intervals, y: Intervals) -> int:
    total = 0
    for a, b in x:
        for c, d in y:
            total += max(0, min(b, d) - max(a, c))
    return total


def t1_match(
    gold: Sequence[GoldDeficiency],
    pred: Sequence[str | _HasQuote],
    letter_text: str,
) -> T1Match:
    """Score predicted quotes against gold deficiencies on one letter."""
    furniture = furniture_ranges(letter_text)
    gold_iv = [_subtract(g.span.start, g.span.end, furniture) for g in gold]
    quotes = [p if isinstance(p, str) else p.quote for p in pred]
    located = [match_quote(q, letter_text) for q in quotes]
    pred_iv: list[Intervals | None] = [
        _subtract(m.start, m.end, furniture)
        if m.tier != "0" and m.start is not None and m.end is not None
        else None
        for m in located
    ]
    candidates: list[tuple[float, int, int]] = []
    for gi, gv in enumerate(gold_iv):
        glen = _size(gv)
        for pi, pv in enumerate(pred_iv):
            if pv is None or glen == 0:
                continue
            plen = _size(pv)
            if plen * MAX_LENGTH_RATIO < glen or plen > MAX_LENGTH_RATIO * glen:
                continue
            inter = _intersection(gv, pv)
            iou = inter / (glen + plen - inter)
            if iou >= IOU_THRESHOLD:
                candidates.append((iou, gi, pi))
    candidates.sort(key=lambda c: (-c[0], c[1], c[2]))
    used_g: set[int] = set()
    used_p: set[int] = set()
    matched: list[MatchedPair] = []
    for iou, gi, pi in candidates:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matched.append(MatchedPair(gi, pi, iou, located[pi].tier, located[pi].flags))
    matched.sort(key=lambda m: (m.gold_idx, m.pred_idx))
    n_match = len(matched)
    if not gold and not quotes:
        precision = recall = f1 = 1.0
    else:
        precision = n_match / len(quotes) if quotes else 0.0
        recall = n_match / len(gold) if gold else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return T1Match(
        precision,
        recall,
        f1,
        matched,
        [i for i in range(len(gold)) if i not in used_g],
        [i for i in range(len(quotes)) if i not in used_p],
        [m.tier for m in located],
    )
