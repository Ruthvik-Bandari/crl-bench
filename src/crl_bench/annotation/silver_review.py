"""Text-free log report of the multi-agent silver review (D-024 amendment, item 1).

Four independent AI reviewer agents each review a quarter of the 78 silver letters against the
codebook and propose corrections, each with a codebook rule; an adjudicator agent accepts or
rejects every proposal. This module aggregates the adjudicator's decisions JSONL, one object per
proposal with the fields ``letter_id``, ``def``, ``action``, ``rule`` and ``decision``
(``accepted`` or ``rejected``), into counts per action, per rule and per letter.

Rationales may quote letter text, so they are never read into the report: any other field of a row
is ignored, and ``letter_id``, ``def``, ``action`` and ``rule`` must be short identifiers (a value
that looks like prose is refused rather than printed).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from crl_bench.annotation.silver import AI_DISCLOSURE, LABELS_LINE_AI, SilverError
from crl_bench.hashing import sha256_file

DECISIONS = ("accepted", "rejected")
_IDENT = re.compile(r"[A-Za-z0-9_.:/#+-]{1,48}")


def _ident(row: Mapping[str, Any], key: str, n: int) -> str:
    v = row.get(key)
    s = str(v) if isinstance(v, (str, int)) and not isinstance(v, bool) else ""
    if not _IDENT.fullmatch(s):
        raise SilverError(f"log line {n}: `{key}` is missing or not a short identifier")
    return s


def load_log(path: Path) -> list[dict[str, str]]:
    """The decisions, reduced to the five identifier fields (nothing else is kept)."""
    out: list[dict[str, str]] = []
    for n, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise SilverError(f"log line {n}: not valid JSON") from None
        if not isinstance(row, dict):
            raise SilverError(f"log line {n}: expected a JSON object")
        rec = {k: _ident(row, k, n) for k in ("letter_id", "def", "action", "rule")}
        if row.get("decision") not in DECISIONS:
            raise SilverError(f"log line {n}: `decision` must be accepted or rejected")
        rec["decision"] = row["decision"]
        out.append(rec)
    if not out:
        raise SilverError("the decisions log is empty")
    return out


def _table(title: str, rows: Mapping[str, Counter[str]]) -> list[str]:
    lines = [
        f"| {title} | proposals | accepted | rejected | accept rate |",
        "|---|---|---|---|---|",
    ]
    for k in sorted(rows):
        c = rows[k]
        n = c["accepted"] + c["rejected"]
        lines.append(f"| {k} | {n} | {c['accepted']} | {c['rejected']} | {c['accepted'] / n:.3f} |")
    return lines


def _group(rows: Iterable[dict[str, str]], key: str) -> dict[str, Counter[str]]:
    out: dict[str, Counter[str]] = {}
    for r in rows:
        out.setdefault(r[key], Counter())[r["decision"]] += 1
    return out


def review_report(rows: list[dict[str, str]], *, log_sha256: str) -> str:
    """The committed, text-free report: counts and identifiers only."""
    total = Counter(r["decision"] for r in rows)
    n = len(rows)
    by_action = _group(rows, "action")
    by_rule = _group(rows, "rule")
    by_letter = _group(rows, "letter_id")
    return "\n".join(
        [
            "# Silver review log (D-024 amendment)",
            "",
            f"Labels: {LABELS_LINE_AI}.",
            "",
            f"**{AI_DISCLOSURE}**",
            "",
            "Process: four independent AI reviewer agents each reviewed a quarter of the 78 silver "
            "letters against the codebook and proposed corrections, each with a codebook rule. An "
            "adjudicator agent accepted or rejected every proposal. The accepted corrections "
            "produce `suggestions-v2.jsonl`, which is re-merged into the assisted task file and "
            "turned into silver. This is AI review of AI labels, not human validation.",
            "",
            "Text-free: letter ids, rule ids, action types and counts only. Rationales are not "
            "read or printed.",
            "",
            f"- decisions log sha256: `{log_sha256}`",
            f"- proposals: {n}; accepted {total['accepted']}; rejected {total['rejected']}; "
            f"accept rate {total['accepted'] / n:.3f}",
            f"- letters with at least one proposal: {len(by_letter)}",
            "",
            "## By action type",
            "",
            *_table("action", by_action),
            "",
            "## By codebook rule",
            "",
            *_table("rule", by_rule),
            "",
            "## By letter",
            "",
            *_table("letter", by_letter),
            "",
        ]
    )


def report_from_file(path: Path) -> str:
    return review_report(load_log(path), log_sha256=sha256_file(path))
