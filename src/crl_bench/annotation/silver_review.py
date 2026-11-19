"""Text-free log report of the multi-agent silver review (D-024 amendment, item 1).

Four independent AI reviewer agents each review a quarter of the 78 silver letters against the
codebook and propose corrections, each with a codebook rule; an adjudicator agent accepts or
rejects every proposal. This module aggregates the adjudicator's decisions JSONL, one object per
proposal with the fields ``letter_id``, ``def``, ``action``, ``rule`` and ``decision``
(``accepted`` or ``rejected``), into counts per action, per rule and per letter.

Rationales may quote letter text, so they are never read into the report: any other field of a row
is ignored. Every printed field is checked against a closed set, so prose cannot get through:
``letter_id`` must be a letter id of the gold sample, ``action`` and ``rule`` must be in the fixed
tuples below, ``def`` a deficiency number or ``letter``.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Container, Iterable, Mapping
from pathlib import Path
from typing import Any

from crl_bench.annotation.silver import AI_DISCLOSURE, LABELS_LINE_AI, SilverError
from crl_bench.hashing import sha256_file

DECISIONS = ("accepted", "rejected")
# The values the real decisions log uses (the 54 rows behind reports/silver-review-log.md).
ACTIONS = (
    "consistency", "delete", "edit_category", "edit_flags", "edit_refs", "edit_requests",
    "edit_span",
)  # fmt: skip
# The codebook's rule ids (E1-E9) and the non-codebook ids the real log uses.
RULES = (
    *(f"E{i}" for i in range(1, 10)),
    "E5-E7-Q1", "E9-S1", "S1-boilerplate-Q4", "S2-deficiency-E7", "S2-references",
    "S2-request", "S2-request-Q2", "S2-request-Q3", "S3", "anchor-only", "format",
)  # fmt: skip
# openFDA letter ids are built as crl-<application number or file stem>-<YYYYMMDD|undated>[-n]
# (ingest/openfda.py); the manifest membership below is the real guard.
LETTER_ID = re.compile(r"crl-[a-z0-9]{1,40}-(?:\d{8}|undated)(?:-\d+)?")
_DEF = re.compile(r"[1-9]\d{0,2}|letter")


def sample_letter_ids(path: Path) -> frozenset[str]:
    """Letter ids of the gold-sample manifest (ids only)."""
    return frozenset(json.loads(path.read_text("utf-8"))["letter_ids"])


def _ident(row: Mapping[str, Any], key: str, n: int, allowed: Container[str]) -> str:
    v = row.get(key)
    s = str(v) if isinstance(v, (str, int)) and not isinstance(v, bool) else ""
    ok = bool(_DEF.fullmatch(s)) if key == "def" else s in allowed
    if key == "letter_id":
        ok = ok and bool(LETTER_ID.fullmatch(s))
    if not ok:
        raise SilverError(f"log line {n}: `{key}` is missing or not an allowed value")
    return s


def load_log(path: Path, letter_ids: Container[str]) -> list[dict[str, str]]:
    """The decisions, reduced to the five identifier fields (nothing else is kept). ``letter_ids``
    are the gold sample's; any other value in a printed field is refused."""
    allowed = {"letter_id": letter_ids, "def": (), "action": ACTIONS, "rule": RULES}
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
        rec = {k: _ident(row, k, n, a) for k, a in allowed.items()}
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


def report_from_file(path: Path, sample_manifest: Path) -> str:
    rows = load_log(path, sample_letter_ids(sample_manifest))
    return review_report(rows, log_sha256=sha256_file(path))
