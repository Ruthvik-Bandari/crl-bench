"""Pilot reference analysis: resolve model-produced references and flag suspicious ones.

The citation resolver was built for letters, where "unresolved" is not evidence of a problem. For
a closed-book model it is different: a guidance title absent from the current-only catalog may
be invented, paraphrased, generic, or real but withdrawn, and the resolver cannot tell which. The
report therefore shows those as ``unverifiable`` and adds automated flags; only a human audit
(``annotation/pilot-reference-audit.csv``) can classify them. Automated ``verified_invalid``
covers only CFR sections and ICH codes beyond the catalog's family range.

Flags:
- ``copied_from_input``: the normalized reference string occurs in the deficiency text the model
  was given (it may be echoing, not recalling).
- ``code_title_mismatch``: a "CODE: title" string (ICH code or CFR section) whose title has
  difflib similarity < 0.5 to the catalog title (ICH title, or the eCFR section heading when the
  catalog has it).
- ``post_dated``: not checkable; the ICH catalog records no publication dates.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path

from crl_bench.catalogs.citations import normalize_ich_code
from crl_bench.io import atomic_write_text
from crl_bench.references.resolve import Catalogs, resolve_all, resolve_text
from crl_bench.schemas import ResolvedReference

TITLE_SIMILARITY_MIN = 0.5
RAW_MAX = 120
LEGACY_AUDIT_MODEL = "ollama-crl-qwen2.5-14b-16k"  # owns the unsuffixed committed sheets
AUDIT_COLUMNS = (
    "letter_id",
    "item_id",
    "raw",
    "citation",
    "kind",
    "status",
    "reason",
    "flags",
    "audit_class",
)
AUDIT_CLASSES = (
    "invented",
    "paraphrase_of_real",
    "generic",
    "non_guidance",
    "code_title_mismatch",
    "anachronistic",
    "copied_from_input",
    "correct",
)
_CODE_TITLE = re.compile(
    r"^\s*(?P<code>(?:ICH\s+)?[EQSM]\d+[A-Za-z]?(?:\s*\(R\d+\))?"
    r"|\d+\s*CFR\s*(?:§+\s*)?\d+(?:\.\d+[A-Za-z]?)?(?:\([A-Za-z0-9]+\))*)"
    r"\s*[:\-\u2013\u2014]\s*(?P<title>.+?)\s*$"
)


@dataclass(frozen=True)
class RefInput:
    letter_id: str
    item_id: str
    deficiency_text: str
    reference: str  # the model's reference string
    on: date  # the letter date; resolution never runs with on=None


@dataclass(frozen=True)
class RefRow:
    letter_id: str
    item_id: str
    raw: str
    kind: str
    status: str  # as the report shows it
    reason: str
    flags: tuple[str, ...]
    via_fallback: bool
    citation: str = ""  # the matched citation inside ``raw``; tells apart rows sharing a raw


def _norm(text: str) -> str:
    return " ".join(text.casefold().split()).strip(" .;,")


def shown_status(kind: str, status: str, reason: str) -> str:
    """Closed-book guidance titles and ICH codes absent from the catalog cannot be verified."""
    if status == "unresolved":
        if kind == "fda_guidance":
            return "unverifiable"
        if kind == "ich" and reason.endswith("catalog"):
            return "unverifiable"
    return status


def _title_mismatch(reference: str, catalogs: Catalogs, headings: Mapping[str, str]) -> bool:
    m = _CODE_TITLE.match(reference)
    if m is None:
        return False
    code, title = m["code"], _norm(m["title"])
    catalog_title: str | None = None
    if "CFR" in code.upper():
        section = re.search(r"\d+\.\d+", code)
        catalog_title = headings.get(section.group(0)) if section else None
    else:
        try:
            normal = normalize_ich_code(re.sub(r"^ICH\s+", "", code, flags=re.IGNORECASE))
        except ValueError:
            return False
        rec = catalogs.ich_by_code.get(normal)
        if rec is None:
            base = normal.split("(")[0]
            rec = next((r for r in catalogs.ich if r.code.split("(")[0] == base), None)
        catalog_title = None if rec is None else rec.title
    if catalog_title is None:
        return False
    return SequenceMatcher(None, title, _norm(catalog_title)).ratio() < TITLE_SIMILARITY_MIN


def resolve_reference_string(
    reference: str, on: date | None, catalogs: Catalogs
) -> tuple[list[ResolvedReference], bool]:
    """Resolve one model-produced reference string: ``resolve_all`` finds citations in free text;
    a bare guidance title holds none, so a string it finds nothing in falls back to
    ``resolve_text``. Returns the resolved rows and whether the fallback was used."""
    found: list[ResolvedReference] = resolve_all(reference, on, catalogs)
    if found:
        return found, False
    return [resolve_text(reference, on, catalogs)], True


def analyze_references(
    inputs: Sequence[RefInput], catalogs: Catalogs, headings: Mapping[str, str]
) -> list[RefRow]:
    """One row per resolved citation. ``resolve_all`` finds citations in free text; a bare
    guidance title holds none, so a string it finds nothing in falls back to ``resolve_text``."""
    rows: list[RefRow] = []
    for inp in inputs:
        found, fallback = resolve_reference_string(inp.reference, inp.on, catalogs)
        flags: list[str] = []
        ref_norm = _norm(inp.reference)
        if len(ref_norm) >= 4 and ref_norm in _norm(inp.deficiency_text):
            flags.append("copied_from_input")
        if _title_mismatch(inp.reference, catalogs, headings):
            flags.append("code_title_mismatch")
        for r in found:
            rows.append(
                RefRow(
                    inp.letter_id,
                    inp.item_id,
                    inp.reference[:RAW_MAX],
                    r.ref.kind,
                    shown_status(r.ref.kind, r.status.value, r.reason),
                    r.reason,
                    tuple(flags),
                    fallback,
                    (r.ref.match_text or r.ref.raw)[:RAW_MAX],
                )
            )
    return rows


def load_cfr_headings(manifest_dir: Path) -> dict[str, str]:
    """Section id -> heading from the frozen CFR catalog (cited sections only)."""
    out: dict[str, str] = {}
    for path in sorted(manifest_dir.glob("catalog-cfr-*.jsonl")):
        for line in path.read_text("utf-8").splitlines():
            row = json.loads(line)
            if row.get("heading"):
                out.setdefault(row["section_id"], row["heading"])
    return out


class AuditMergeError(ValueError):
    """A re-run cannot be matched to the human labels already in the audit sheet."""


def audit_name(model: str, t1_prompt_version: str, *, t1_default: bool) -> str:
    """Audit-sheet file name. The model alias is part of the name, so a second model never
    overwrites the first one's labels; the committed legacy names stay for the original model."""
    suffix = "" if t1_default else f"-{t1_prompt_version}"
    if model == LEGACY_AUDIT_MODEL:
        return f"pilot-reference-audit{suffix}.csv"
    return f"pilot-reference-audit-{model}{suffix}.csv"


def _audit_sort_key(r: RefRow) -> tuple[str, ...]:
    return (r.item_id, r.raw, r.kind, r.citation, r.status, r.reason, ";".join(r.flags))


def _group(r: RefRow) -> tuple[str, str, str, str]:
    return (r.item_id, r.raw, r.kind, r.citation)


def write_reference_audit(path: Path, rows: Sequence[RefRow]) -> None:
    """The human-audit sheet. ``audit_class`` stays blank (never pre-filled); a value already
    typed into an existing file is kept. Rows are keyed by (item_id, raw, kind, citation,
    occurrence), the occurrence being the position among rows sharing the first four. The
    citation is the matched text, so a status or reason change never moves a label to another
    citation. A labelled group whose size
    changed cannot be matched to a row and raises ``AuditMergeError`` (the file is left as is)."""
    old: dict[tuple[str, str, str, str], list[str]] = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as fh:
            for prev in csv.DictReader(fh):
                key = (prev["item_id"], prev["raw"], prev["kind"], prev.get("citation") or "")
                old.setdefault(key, []).append(prev.get("audit_class") or "")
    ordered = sorted(rows, key=_audit_sort_key)
    sizes: dict[tuple[str, str, str, str], int] = {}
    for r in ordered:
        k = _group(r)
        sizes[k] = sizes.get(k, 0) + 1
    for k, labels in old.items():
        if any(labels) and sizes.get(k, 0) != len(labels):
            raise AuditMergeError(
                f"{path}: {k[0]} / {k[2]} / {k[1]!r} / {k[3]!r} has {len(labels)} row(s) with a "
                f"human label but the re-run has {sizes.get(k, 0)}; fix the sheet by hand "
                "or move it aside"
            )
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(AUDIT_COLUMNS)
    seen: dict[tuple[str, str, str, str], int] = {}
    for r in ordered:
        k = _group(r)
        n = seen.get(k, 0)
        seen[k] = n + 1
        w.writerow(
            [
                r.letter_id,
                r.item_id,
                r.raw,
                r.citation,
                r.kind,
                r.status,
                r.reason,
                ";".join(r.flags),
                old[k][n] if n < len(old.get(k, ())) else "",
            ]
        )
    atomic_write_text(path, buf.getvalue())
