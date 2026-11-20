"""The point-in-time (PIT) rule: which documents may be retrieved for a letter dated ``on``.

* eCFR: eligible iff ``valid_from <= on`` and (``valid_to`` is null or ``on < valid_to``), so
  exactly one version of a section is eligible inside its history. With ``cfr_clamp`` a date
  before the part's history start is evaluated at that start and flagged ``clamped``
  (ruling R3, as the PR 3 resolver does).
* ICH (ruling R5): eligible iff ``valid_from <= on`` and (``valid_to`` is null or ``on <
  valid_to``). ``valid_from`` is the Step 4 date from ``ich-dates.yaml``, ``valid_to`` the next
  revision's date in its supersession chain (``ich-chains.yaml``; addenda supersede nothing), so
  one revision per chain is eligible on any day; undated ICH is never eligible.
* FDA guidance: eligible for every date (ruling R2), flagged ``anachronistic`` when the
  catalog issue date postdates ``on``; ``strict_guidance`` excludes those and guidance whose
  version is not a date (sensitivity row).
* Any other undated document is never eligible. This is always a pre-filter.

A ``PitContext`` is built only by ``PitContext.from_corpus`` over the FULL corpus, so history
starts never depend on which documents are being asked about, and clamping and strictness
come from config.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from crl_bench.schemas import CorpusDoc, PitSection


class PitStatus(NamedTuple):
    eligible: bool
    anachronistic: bool  # guidance whose current version postdates ``on`` (metadata only)
    clamped: bool  # evaluated at the part's history start because ``on`` precedes it


def cfr_part(source_id: str) -> str:
    """``314.50`` -> ``314``."""
    return source_id.split(".", 1)[0]


def history_starts(docs: Iterable[CorpusDoc]) -> dict[str, date]:
    """Earliest eCFR version date per part, over the given documents."""
    starts: dict[str, date] = {}
    for doc in docs:
        if doc.kind == "cfr" and doc.valid_from is not None:
            part = cfr_part(doc.source_id)
            if part not in starts or doc.valid_from < starts[part]:
                starts[part] = doc.valid_from
    return starts


def _issue_date(doc: CorpusDoc) -> date | None:
    try:
        return date.fromisoformat(doc.version)
    except ValueError:
        return None


@dataclass(frozen=True, init=False)
class PitContext:
    """Letter date plus the corpus-wide facts the rule needs. Build with ``from_corpus``."""

    on: date
    clamp: bool
    strict_guidance: bool
    starts: Mapping[str, date]  # eCFR history start per part, over the full corpus

    @classmethod
    def from_corpus(
        cls,
        all_docs: Iterable[CorpusDoc],
        pit: PitSection,
        on: date,
        strict_guidance: bool | None = None,
    ) -> PitContext:
        ctx = object.__new__(cls)
        strict = pit.strict_guidance if strict_guidance is None else strict_guidance
        for name, value in (
            ("on", on),
            ("clamp", pit.cfr_clamp),
            ("strict_guidance", strict),
            ("starts", MappingProxyType(history_starts(all_docs) if pit.cfr_clamp else {})),
        ):
            object.__setattr__(ctx, name, value)
        return ctx


def pit_status(doc: CorpusDoc, ctx: PitContext) -> PitStatus:
    """Eligibility of ``doc`` under ``ctx`` (see the module docstring)."""
    if doc.kind == "fda_guidance":
        issued = _issue_date(doc)
        anachronistic = issued is not None and issued > ctx.on
        # Undated guidance cannot be shown to precede ``on``: strict mode excludes it too.
        excluded = ctx.strict_guidance and (anachronistic or issued is None)
        return PitStatus(not excluded, anachronistic, False)
    if doc.valid_from is None:
        return PitStatus(False, False, False)
    at, clamped = ctx.on, False
    if doc.kind == "cfr" and ctx.clamp:
        start = ctx.starts.get(cfr_part(doc.source_id))
        if start is not None and ctx.on < start:
            at, clamped = start, True
    ok = doc.valid_from <= at and (doc.valid_to is None or at < doc.valid_to)
    return PitStatus(ok, False, clamped and ok)


def eligible(doc: CorpusDoc, ctx: PitContext) -> bool:
    return pit_status(doc, ctx).eligible


def eligible_mask(
    doc_index_of_chunk: Sequence[int], docs: Sequence[CorpusDoc], ctx: PitContext
) -> npt.NDArray[np.bool_]:
    """Per-chunk mask: eligibility is computed once per document, then indexed by chunk."""
    per_doc = np.fromiter((eligible(d, ctx) for d in docs), dtype=np.bool_, count=len(docs))
    index = np.asarray(doc_index_of_chunk, dtype=np.intp)
    return per_doc[index] if index.size else np.zeros(0, dtype=np.bool_)
