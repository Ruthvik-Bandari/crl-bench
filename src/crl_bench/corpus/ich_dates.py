"""ICH point-in-time validity: per-revision dates and explicit supersession chains.

``ich-dates.yaml`` gives every ingested revision its Step 4 (or adoption) date and where it
was read. ``ich-chains.yaml`` lists chains (oldest to newest) and addenda. A revision is valid
from its date until the next revision's date in its chain, so exactly one revision of a chain
is eligible on any day. Revisions of one guideline outside a chain must be addenda, which
supersede nothing. An ingested revision without a date refuses the build.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from crl_bench.corpus.config import UniqueKeyLoader


class IchDatesError(ValueError):
    pass


class IchDate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    date: date
    source: Literal["page1", "history_table", "adopted_line"]
    page: int
    milestone: Literal["step4", "step2_draft"]


class IchChains(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    chains: list[list[str]]
    addenda: list[str]


def _load(path: Path) -> Any:
    try:
        return yaml.load(path.read_text("utf-8"), Loader=UniqueKeyLoader)  # noqa: S506 - SafeLoader
    except yaml.YAMLError as exc:
        problem = getattr(exc, "problem", None) or "invalid YAML"
        raise IchDatesError(f"{path}: {problem}") from exc


def load_ich_dates(path: Path) -> dict[str, IchDate]:
    raw = _load(path)
    try:
        return {str(k): IchDate.model_validate(v) for k, v in raw["entries"].items()}
    except (ValidationError, KeyError, TypeError, AttributeError) as exc:
        raise IchDatesError(
            f"{path}: expected `entries: {{code: {{date, source, page}}}}`"
        ) from exc


def load_ich_chains(path: Path) -> IchChains:
    try:
        return IchChains.model_validate(_load(path))
    except ValidationError as exc:
        raise IchDatesError(f"{path}: expected `chains:` and `addenda:` lists") from exc


def _base(code: str) -> str:
    return code.split("(", 1)[0]


def ich_validity(
    codes: Iterable[str], dates: Mapping[str, IchDate], chains: IchChains
) -> dict[str, tuple[date, date | None]]:
    """``code -> (valid_from, valid_to)`` for the ingested ``codes``; raises on any gap.

    Asserts: every code is dated; chains are in strictly increasing date order (so mutually
    exclusive); every code of a guideline with several ingested revisions is in a chain or an
    addendum (the one possible leftover is the original text of an addended guideline).
    """
    ingested = sorted(set(codes))
    undated = [c for c in ingested if c not in dates]
    if undated:
        raise IchDatesError(f"ICH revisions without a date in ich-dates.yaml: {undated}")
    seen: dict[str, int] = {}
    valid: dict[str, tuple[date, date | None]] = {c: (dates[c].date, None) for c in ingested}
    for n, chain in enumerate(chains.chains):
        members = [c for c in chain if c in valid]
        for c in chain:
            if c in seen:
                raise IchDatesError(f"{c} is in more than one chain")
            seen[c] = n
        if len({_base(c) for c in chain}) != 1:
            raise IchDatesError(f"chain mixes guidelines: {chain}")
        stamps = [dates[c].date for c in members]
        if any(a >= b for a, b in pairwise(stamps)):
            raise IchDatesError(f"chain {chain} is not in strictly increasing date order")
        for old, new in pairwise(members):
            valid[old] = (dates[old].date, dates[new].date)
    bad_addenda = [a for a in chains.addenda if a in seen]
    if bad_addenda:
        raise IchDatesError(f"addenda also in a chain: {bad_addenda}")
    by_base: dict[str, list[str]] = {}
    for c in ingested:
        by_base.setdefault(_base(c), []).append(c)
    for base, group in sorted(by_base.items()):
        loose = [c for c in group if c not in seen and c not in chains.addenda]
        if len(group) > 1 and len(loose) > 1:
            raise IchDatesError(
                f"several ICH revisions of {base} are neither chained nor addenda: {loose}"
            )
        if len(loose) == 1 and any(seen.get(c) is not None for c in group):
            raise IchDatesError(f"{loose[0]} is outside the {base} chain; chain or add it")
    return valid
