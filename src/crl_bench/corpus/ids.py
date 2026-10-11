"""Stable document and section ids. Every id built here satisfies the citation-id grammar.

A slug that is lossless (nothing dropped, nothing case-folded unless allowed) is used as is.
Otherwise a ``-<sha8>`` of the original text is appended, so distinct inputs never collide.
"""

from __future__ import annotations

import re
from datetime import date

from crl_bench.hashing import sha256_text

_MAX_SLUG = 120
_NON_SLUG = re.compile(r"[^a-z0-9._]+")
_SIMPLE = re.compile(r"[a-z0-9]+")


def _suffix(original: str) -> str:
    return sha256_text(original)[:8]


def _slug(value: str, *, fold: bool = False, normalized: str | None = None) -> str:
    """Slug of ``value``; lossy or over-long slugs get a sha8 of the original appended.

    ``fold`` accepts lowercasing as lossless. ``normalized`` is a pre-normalised form that
    stands in for ``value`` when judging losslessness (the documented ICH mapping).
    """
    base = value if normalized is None else normalized
    slug = _NON_SLUG.sub("-", base.lower()).strip("-.")
    lossless = bool(slug) and (slug == base or (fold and slug == base.lower()))
    if len(slug) > _MAX_SLUG:
        slug, lossless = slug[:_MAX_SLUG].rstrip("-."), False
    return slug if lossless else f"{slug}-{_suffix(value)}" if slug else _suffix(value)


def cfr_doc_id(section: str, version: date) -> str:
    """``cfr-314.50-v20161229``."""
    return f"cfr-{_slug(section)}-v{version:%Y%m%d}"


def ich_doc_id(source_id: str) -> str:
    """``Q1A(R2)`` -> ``ich-q1a-r2`` (case and the parentheses are the documented mapping)."""
    return (
        f"ich-{_slug(source_id, normalized=source_id.lower().replace('(', '-').replace(')', ''))}"
    )


def guidance_doc_id(guidance_id: str) -> str:
    """``fdag-<slug>``."""
    return f"fdag-{_slug(guidance_id)}"


def section_slug(heading_number: str) -> str:
    """``2.1.4`` -> ``2.1.4``; ``IV.A`` -> ``iv.a``; an empty slug becomes a bare hash."""
    return _slug(heading_number, fold=True)


def cfr_paragraph_slug(paragraph: str) -> str:
    """``(b)(1)`` -> ``p-b-1``. Anything not exactly lowercase ``(x)(y)`` groups is hashed."""
    groups = re.findall(r"\(([^)]*)\)", paragraph)
    if not groups:
        return "body"
    lossless = "".join(f"({g})" for g in groups) == paragraph and all(
        _SIMPLE.fullmatch(g) for g in groups
    )
    slug = "-".join(["p", *(_NON_SLUG.sub("-", g.lower()).strip("-.") or "x" for g in groups)])
    return slug if lossless else f"{slug}-{_suffix(paragraph)}"
