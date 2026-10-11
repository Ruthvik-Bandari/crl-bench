"""MiniCheck's premise chunking, torch-free.

The reference code (``minicheck_web/inference.py`` at the pinned revision) does not cut a
document into fixed word windows. It splits the text into sentences (nltk punkt; the newline
structure kept as ``"\\n"`` tokens), then packs whole sentences into chunks: a new chunk starts
when adding the next sentence would push the chunk past ``chunk_words`` whitespace words. A
single sentence longer than that stays one chunk. Chunks are joined with single spaces,
``" \\n "`` becomes ``"\\n"``, the ends are stripped and empty chunks are dropped. The support
score of a premise is the max over its chunks.

``split_sentences`` is a rule-based stand-in for punkt (no nltk dependency, no data download).
It splits at ``.!?`` followed by whitespace and a capital letter, digit, quote or bracket, except
after common abbreviations. Where it disagrees with punkt on a premise longer than
``chunk_words`` words, chunk edges can differ; a premise of at most ``chunk_words`` words is one
chunk either way (only its inter-sentence whitespace is normalized, as in the reference).
"""

from __future__ import annotations

import re
from typing import Final

from crl_bench.verification.claims import ends_in_abbreviation

SENTENCE_SPLITTER_VERSION: Final = "rule-v1"  # bump when split_sentences changes (keys every score)
_BOUNDARY: Final = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9(\"'\[])")


def split_sentences(block: str) -> list[str]:
    """Sentences of one line of text (no newline inside)."""
    text = block.strip()
    if not text:
        return []
    out: list[str] = []
    start = 0
    for m in _BOUNDARY.finditer(text):
        if ends_in_abbreviation(text[start : m.start()]):
            continue
        out.append(text[start : m.start()].strip())
        start = m.end()
    out.append(text[start:].strip())
    return [s for s in out if s]


def sentences_with_newlines(text: str) -> list[str]:
    """The reference's ``sent_tokenize_with_newlines``: sentences, with ``"\\n"`` tokens."""
    tokens: list[str] = []
    for block in text.split("\n"):
        tokens.extend(split_sentences(block))
        tokens.append("\n")
    return tokens[:-1]


def minicheck_chunks(premise: str, chunk_words: int) -> list[str]:
    """The chunks MiniCheck scores a premise in (never empty: an empty premise is ``[""]``)."""
    sents = sentences_with_newlines(premise) or [""]
    packed: list[str] = []
    current: list[str] = []
    count = 0
    for sent in sents:
        n = len(sent.split())
        if count + n > chunk_words:
            packed.append(" ".join(current))
            current, count = [sent], n
        else:
            current.append(sent)
            count += n
    if current:
        packed.append(" ".join(current))
    chunks = [c.replace(" \n ", "\n").strip() for c in packed]
    return [c for c in chunks if c] or [""]
