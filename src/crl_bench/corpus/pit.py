"""The point-in-time (PIT) rule: which documents may be retrieved for a letter dated ``on``.

* eCFR: eligible iff ``valid_from <= on`` and (``valid_to`` is null or ``on < valid_to``), so
  exactly one version of a section is eligible inside its history. With ``cfr_clamp`` a date
  before the part's history start is evaluated at that start and flagged ``clamped``
  (ruling R3, as the PR 3 resolver does).
* ICH: eligible iff Step 4 date ``<= on``; undated ICH is never eligible.
* FDA guidance: eligible for every date (ruling R2), flagged ``anachronistic`` when the
  catalog issue date postdates ``on``; ``strict_guidance`` excludes those (sensitivity row).
* Any other undated document is never eligible. This is always a pre-filter.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from crl_bench.schemas import CorpusDoc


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


def pit_status(
    doc: CorpusDoc,
    on: date,
    *,
    starts: Mapping[str, date] | None = None,
    strict_guidance: bool = False,
) -> PitStatus:
    """Eligibility of ``doc`` on ``on``. ``starts`` (from ``history_starts``) enables clamping."""
    if doc.kind == "fda_guidance":
        issued = _issue_date(doc)
        anachronistic = issued is not None and issued > on
        return PitStatus(not (strict_guidance and anachronistic), anachronistic, False)
    if doc.valid_from is None:
        return PitStatus(False, False, False)
    at, clamped = on, False
    if doc.kind == "cfr" and starts is not None:
        start = starts.get(cfr_part(doc.source_id))
        if start is not None and on < start:
            at, clamped = start, True
    ok = doc.valid_from <= at and (doc.valid_to is None or at < doc.valid_to)
    return PitStatus(ok, False, clamped and ok)


def eligible(
    doc: CorpusDoc,
    on: date,
    *,
    starts: Mapping[str, date] | None = None,
    strict_guidance: bool = False,
) -> bool:
    return pit_status(doc, on, starts=starts, strict_guidance=strict_guidance).eligible


def eligible_mask(
    docs_of_chunks: Iterable[CorpusDoc],
    on: date,
    *,
    cfr_clamp: bool = False,
    strict_guidance: bool = False,
    starts: Mapping[str, date] | None = None,
) -> npt.NDArray[np.bool_]:
    """Boolean mask aligned with ``docs_of_chunks`` (one entry per chunk, its document).

    Pass ``starts`` (computed once over the whole corpus) when ``docs_of_chunks`` repeats
    documents; otherwise it is derived from the given documents when ``cfr_clamp`` is set.
    """
    docs = list(docs_of_chunks)
    if cfr_clamp and starts is None:
        starts = history_starts(docs)
    use = starts if cfr_clamp else None
    return np.fromiter(
        (eligible(d, on, starts=use, strict_guidance=strict_guidance) for d in docs),
        dtype=np.bool_,
        count=len(docs),
    )
