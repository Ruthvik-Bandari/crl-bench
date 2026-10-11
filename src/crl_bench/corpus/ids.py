"""Stable document and section ids. Every id built here satisfies the citation-id grammar."""

from __future__ import annotations

import re
from datetime import date

from crl_bench.hashing import sha256_text

_MAX_SLUG = 120
_NON_SLUG = re.compile(r"[^a-z0-9._]+")


def _slug(value: str) -> str:
    return _NON_SLUG.sub("-", value.lower()).strip("-.")


def cfr_doc_id(section: str, version: date) -> str:
    """``cfr-314.50-v20161229``."""
    return f"cfr-{_slug(section)}-v{version:%Y%m%d}"


def ich_doc_id(source_id: str) -> str:
    """``Q1A(R2)`` -> ``ich-q1a-r2``."""
    return f"ich-{_slug(source_id)}"


def guidance_doc_id(guidance_id: str) -> str:
    """``fdag-<slug>``; a slug over 120 characters is cut and given a sha8 suffix."""
    slug = _slug(guidance_id)
    if len(slug) > _MAX_SLUG:
        slug = f"{slug[:_MAX_SLUG].rstrip('-.')}-{sha256_text(slug)[:8]}"
    return f"fdag-{slug}"


def section_slug(heading_number: str) -> str:
    """``2.1.4`` -> ``2.1.4``; ``IV.A`` -> ``iv.a``."""
    return _slug(heading_number) or "body"


def cfr_paragraph_slug(paragraph: str) -> str:
    """``(b)(1)`` -> ``p-b-1``."""
    parts = re.findall(r"\(([^)]+)\)", paragraph)
    return "-".join(["p", *(_slug(p) for p in parts if _slug(p))]) if parts else "body"
