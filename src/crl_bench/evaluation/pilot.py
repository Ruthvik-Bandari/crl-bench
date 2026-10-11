"""Hand-segmentation support for the pilot: the gold template."""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from pathlib import Path

from crl_bench.io import atomic_write_text

TEMPLATE_COLUMNS = ("letter_id", "deficiency_idx", "quote", "summary")
TEMPLATE_ROWS_PER_LETTER = 10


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
