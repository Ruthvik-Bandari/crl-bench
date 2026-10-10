"""Hand-segmentation support for the pilot: the gold template and the T1 recall scorer."""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from difflib import SequenceMatcher
from pathlib import Path
from typing import NamedTuple

from crl_bench.io import atomic_write_text

TEMPLATE_COLUMNS = ("letter_id", "deficiency_idx", "quote", "summary")
TEMPLATE_ROWS_PER_LETTER = 10
MATCH_THRESHOLD = 0.8
MAX_LENGTH_RATIO = 3


def _tokens(text: str) -> set[str]:
    return set(text.casefold().split())  # split() also normalizes whitespace


def token_set_ratio(a: str, b: str) -> float:
    """Whitespace-normalized token-set similarity in [0, 1] (the fuzzywuzzy recipe, on difflib).

    Containment scores 1.0: if every token of one string occurs in the other, the ratio is 1.
    """
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    common = " ".join(sorted(ta & tb))
    only_a = " ".join(sorted(ta - tb))
    only_b = " ".join(sorted(tb - ta))
    joined_a = f"{common} {only_a}".strip()
    joined_b = f"{common} {only_b}".strip()
    pairs = ((common, joined_a), (common, joined_b), (joined_a, joined_b))
    return max(SequenceMatcher(None, x, y).ratio() for x, y in pairs if x or y)


class T1Score(NamedTuple):
    recall: float  # matched gold quotes / gold quotes
    precision: float  # matched predicted quotes / predicted quotes (0.0 with no predictions)


def _norm_len(text: str) -> int:
    return len(" ".join(text.split()))


def t1_recall(gold_quotes: Sequence[str], predicted_quotes: Sequence[str]) -> T1Score:
    """Score predicted deficiency quotes against hand-segmented gold quotes.

    Deprecated: this is a text-only containment heuristic with no lower length bound (a short
    fragment can match a long gold item, PR 4 I7). For frozen gold use
    ``crl_bench.evaluation.t1.t1_match``, which locates quotes in the letter and compares spans.
    Kept for the Week-1 hand-segmentation CSV workflow only.

    A pair may match when its token-set ratio is >= 0.8 and the predicted quote is at most
    ``MAX_LENGTH_RATIO`` times as long as the gold quote (so one whole-letter quote cannot cover
    every gold item). Pairs are assigned one-to-one, greedily from the most similar, so a
    prediction counts for at most one gold quote and merged or split items are penalized.
    """
    if not gold_quotes:
        raise ValueError("no gold quotes: recall is undefined")
    pairs = sorted(
        (
            (-score, gi, pi)
            for gi, g in enumerate(gold_quotes)
            for pi, p in enumerate(predicted_quotes)
            if _norm_len(p) <= MAX_LENGTH_RATIO * _norm_len(g)
            and (score := token_set_ratio(g, p)) >= MATCH_THRESHOLD
        )
    )
    used_gold: set[int] = set()
    used_pred: set[int] = set()
    for _neg, gi, pi in pairs:
        if gi not in used_gold and pi not in used_pred:
            used_gold.add(gi)
            used_pred.add(pi)
    matched = len(used_gold)
    precision = matched / len(predicted_quotes) if predicted_quotes else 0.0
    return T1Score(matched / len(gold_quotes), precision)


def write_gold_template(path: Path, letter_ids: Sequence[str]) -> None:
    """CSV with ``TEMPLATE_ROWS_PER_LETTER`` empty rows per letter (letter_id and index only)."""
    rows = [
        {"letter_id": lid, "deficiency_idx": str(i), "quote": "", "summary": ""}
        for lid in letter_ids
        for i in range(1, TEMPLATE_ROWS_PER_LETTER + 1)
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=TEMPLATE_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(path, buf.getvalue())


def load_gold_quotes(path: Path) -> dict[str, list[str]]:
    """Filled rows only (a non-empty quote), grouped by letter in file order."""
    out: dict[str, list[str]] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if (row.get("quote") or "").strip():
                out.setdefault(row["letter_id"], []).append(row["quote"])
    return out
