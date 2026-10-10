"""Normalize PDF page text before it becomes canonical letter text."""

from __future__ import annotations

import re
import unicodedata

# U+FFFE (with the newline PDFium emits after it) marks a soft hyphenation break.
_HYPHEN_BREAK = re.compile("￾\n?")
# C0 controls except \n (0x0A) and \t (0x09).
_C0 = re.compile("[\x00-\x08\x0b-\x1f]")
_PRIVATE_USE = re.compile("[-]")


def normalize_text(s: str) -> str:
    """CRLF/CR to LF, drop hyphenation marks, controls to space, private use to a bullet, NFC."""
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _HYPHEN_BREAK.sub("", s)
    s = _C0.sub(" ", s)
    s = _PRIVATE_USE.sub("•", s)
    return unicodedata.normalize("NFC", s)
