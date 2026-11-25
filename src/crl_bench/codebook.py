"""Drift check: the codebook's quoted blocks must equal their sources (D-015, model prompts).

``protocols/annotation.md`` holds hand-copied blocks between ``<!-- BEGIN VERBATIM name -->`` and
``<!-- END VERBATIM -->`` markers, each line prefixed with ``> ``. ``check_codebook`` compares every
block with its source after whitespace normalization and reports each mismatch.
"""

from __future__ import annotations

import re
from pathlib import Path

CODEBOOK = Path("protocols/annotation.md")
DECISIONS = Path("protocols/decisions.md")
T1_PROMPT = Path("prompts/t1_extraction.v2.md")
T23_PROMPT = Path("prompts/t2t3_classify_map_closed.v1.md")

D015_BLOCKS = (
    "unit_rule",
    "cross_ref",
    "boilerplate",
    "quote_redaction",
    "page_headers",
    "d015_empty",
)
ALL_BLOCKS = (
    *D015_BLOCKS,
    "t1_unit",
    "t1_boilerplate",
    "t1_page_header",
    "t1_redactions",
    "categories",
    "tiebreak",
    "t23_abstain",
    "t23_references",
)


class CodebookError(Exception):
    """A source anchor or a codebook block could not be found."""


def norm(text: str) -> str:
    return " ".join(text.split())


def _between(text: str, start: str, end: str | None) -> str:
    i = text.find(start)
    if i < 0:
        raise CodebookError(f"source anchor not found: {start!r}")
    if end is None:
        return text[i:]
    j = text.find(end, i)
    if j < 0:
        raise CodebookError(f"source end anchor not found: {end!r}")
    return text[i:j]


def d015_bullets(decisions: str) -> list[str]:
    body = _between(decisions, "8. **Deficiency unit rule", "Pilot scoring:")
    body = body[body.index("\n   - ") :]
    return [norm(p.removeprefix("- ")) for p in re.split(r"\n   - ", body) if p.strip()]


def source_blocks(root: Path) -> dict[str, str]:
    """Normalized source text for every quoted block."""
    bullets = d015_bullets((root / DECISIONS).read_text(encoding="utf-8"))
    if len(bullets) != len(D015_BLOCKS):
        raise CodebookError(f"D-015 item 8 has {len(bullets)} bullets, expected {len(D015_BLOCKS)}")
    out = dict(zip(D015_BLOCKS, bullets, strict=True))
    t1 = (root / T1_PROMPT).read_text(encoding="utf-8")
    t23 = (root / T23_PROMPT).read_text(encoding="utf-8")
    out["t1_unit"] = norm(_between(t1, "A deficiency is one item", "\n\nExclude boilerplate"))
    out["t1_boilerplate"] = norm(_between(t1, "Exclude boilerplate:", "\n\nRedactions:"))
    out["t1_page_header"] = norm(_between(t1, "Omit page headers", "\n- summary:"))
    out["t1_redactions"] = norm(_between(t1, "Redactions:", "\n\nIf the letter contains"))
    out["categories"] = norm(_between(t23, "- clinical_efficacy:", "\n\nTie-break:"))
    out["tiebreak"] = norm(_between(t23, "Tie-break:", "\n\nTask:"))
    out["t23_abstain"] = norm(_between(t23, "If the text is too redacted", "\n\nOutput:"))
    out["t23_references"] = norm(_between(t23, "- references:", "\n\nThis is a closed-book"))
    return out


def codebook_blocks(text: str) -> dict[str, str]:
    """Raw (marker-stripped, un-normalized) text of every VERBATIM block."""
    found = re.findall(r"<!-- BEGIN VERBATIM (\w+) -->\n(.*?)\n<!-- END VERBATIM -->", text, re.S)
    return {
        name: "\n".join(ln.removeprefix("> ").removeprefix(">") for ln in body.split("\n"))
        for name, body in found
    }


def check_codebook(root: Path) -> list[str]:
    """Return one message per drifted, missing or unknown block (empty list means no drift)."""
    sources = source_blocks(root)
    blocks = codebook_blocks((root / CODEBOOK).read_text(encoding="utf-8"))
    errors: list[str] = []
    for name in ALL_BLOCKS:
        if name not in blocks:
            errors.append(f"{name}: block missing from {CODEBOOK}")
        elif norm(blocks[name]) != sources[name]:
            errors.append(f"{name}: differs from its source")
    errors.extend(f"{n}: unknown block" for n in blocks if n not in ALL_BLOCKS)
    return errors
