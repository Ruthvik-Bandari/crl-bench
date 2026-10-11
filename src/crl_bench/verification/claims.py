"""Split a plan action into claims: one sentence each (C-5)."""

from __future__ import annotations

import re
from typing import Final

_BOUNDARY: Final = re.compile(r"(?<=[.;!?])\s+(?=[A-Z(])")
# Abbreviations whose period never ends a sentence. Decimals and CFR numbers ("211.166") have no
# whitespace after the period, so the boundary pattern never meets them; "(b) (4)" has no
# sentence punctuation inside.
_PROTECTED: Final = frozenset(
    {"e.g.", "i.e.", "u.s.", "no.", "nos.", "dr.", "mr.", "ms.", "vs.", "fig.", "sec.", "inc.",
     "ltd.", "approx."}
)  # fmt: skip


def _ends_in_abbreviation(head: str) -> bool:
    token = head.rsplit(" ", 1)[-1].lower()
    return token in _PROTECTED or head.lower().endswith("et al.")


def split_claims(action: str) -> list[str]:
    """The sentences of ``action`` (whitespace-normalized). A piece with no letter is merged
    into its neighbour rather than dropped, so joining the claims with single spaces always
    reproduces the normalized action; an action with no letter at all is one claim. An empty
    action gives no claims."""
    text = " ".join(action.split())
    if not text:
        return []
    pieces: list[str] = []
    start = 0
    for m in _BOUNDARY.finditer(text):
        if _ends_in_abbreviation(text[start : m.start()]):
            continue
        pieces.append(text[start : m.start()])
        start = m.end()
    pieces.append(text[start:])
    claims: list[str] = []
    carry = ""
    for piece in pieces:
        piece = f"{carry} {piece}".strip() if carry else piece
        carry = ""
        if any(ch.isalpha() for ch in piece):
            claims.append(piece)
        elif claims:
            claims[-1] = f"{claims[-1]} {piece}"
        else:
            carry = piece
    if carry:  # no piece had a letter
        claims.append(carry)
    return claims
