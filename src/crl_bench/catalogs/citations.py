"""Find CFR and ICH citations in canonical letter text.

Deliberately simple: Task 4's resolver owns the real extractor. These patterns only tell the
catalogs which sections and codes the letters need.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from crl_bench.schemas import ExtractedLetter, LetterRecord

CFR_RE = re.compile(r"21\s*C\.?F\.?R\.?\s*(?:§\s*)?(\d{3})\.(\d+)")
ICH_RE = re.compile(r"ICH\s+([EQSM])\s?(\d+[A-Z]?)(\s?\(R\d\))?", re.IGNORECASE)
_CODE_RE = re.compile(r"^(?:ICH\s+)?([EQSM])\s?(\d+[A-Z]?)\s?(\(R\d\))?$", re.IGNORECASE)


def normalize_ich_code(text: str) -> str:
    """``"ICH Q3B (R2)"``, ``"Q3B (R2)"`` and ``"q3b(r2)"`` all become ``"Q3B(R2)"``."""
    m = _CODE_RE.fullmatch(text.strip())
    if m is None:
        raise ValueError(f"not an ICH code: {text!r}")
    return _join(m.group(1), m.group(2), m.group(3))


def _join(family: str, number: str, revision: str | None) -> str:
    return (family + number + (revision or "").replace(" ", "")).upper()


def cfr_sections_in(text: str) -> list[str]:
    return [f"{part}.{rest}" for part, rest in CFR_RE.findall(text)]


def ich_codes_in(text: str) -> list[str]:
    return [_join(f, n, r) for f, n, r in ICH_RE.findall(text)]


@dataclass(frozen=True, slots=True)
class IncludedLetter:
    letter_id: str
    letter_date: date | None
    text: str


def included_letters(
    manifest_dir: Path, interim_dir: Path, export: str
) -> Iterator[IncludedLetter]:
    """Included letters (those with canonical text) joined with their manifest dates."""
    dates: dict[str, date | None] = {}
    manifest = manifest_dir / f"openfda-crl-{export}.jsonl"
    for line in manifest.read_text("utf-8").splitlines():
        rec = LetterRecord.model_validate_json(line)
        dates[rec.letter_id] = rec.letter_date
    extracted = interim_dir / "letters" / export / "extracted.jsonl"
    with extracted.open(encoding="utf-8") as fh:
        for line in fh:
            row = ExtractedLetter.model_validate_json(line)
            yield IncludedLetter(row.letter_id, dates[row.letter_id], row.text)
