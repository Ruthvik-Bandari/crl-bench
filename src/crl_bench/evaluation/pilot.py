"""Hand-segmentation support for the pilot: the gold template and the T1 recall scorer."""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from difflib import SequenceMatcher
from pathlib import Path

from crl_bench.io import atomic_write_text

TEMPLATE_COLUMNS = ("letter_id", "deficiency_idx", "quote", "summary")
TEMPLATE_ROWS_PER_LETTER = 10
MATCH_THRESHOLD = 0.8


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


def t1_recall(gold_quotes: Sequence[str], predicted_quotes: Sequence[str]) -> float:
    """Fraction of gold quotes matched by at least one predicted quote (token-set ratio >= 0.8).

    A predicted quote may match several gold quotes (no one-to-one assignment), so a model that
    merges items is not penalized here; judge splitting and merging separately.
    """
    if not gold_quotes:
        raise ValueError("no gold quotes: recall is undefined")
    hit = sum(
        any(token_set_ratio(g, p) >= MATCH_THRESHOLD for p in predicted_quotes) for g in gold_quotes
    )
    return hit / len(gold_quotes)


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
