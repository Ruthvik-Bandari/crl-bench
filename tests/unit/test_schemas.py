from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from crl_bench.schemas import (
    ActionBasis,
    Category,
    CharSpan,
    ClassificationMappingOutput,
    GuidanceReference,
    PlanAction,
    PlanStatus,
    RemediationOutput,
    format_citation_id,
    parse_citation_id,
)

_doc = st.from_regex(r"[a-z0-9][a-z0-9._-]{0,20}", fullmatch=True)
_section = st.from_regex(r"[A-Za-z0-9.()_-]{1,20}", fullmatch=True)


@given(doc=_doc, section=_section, chunk=st.integers(min_value=0, max_value=10_000))
def test_citation_id_round_trips(doc: str, section: str, chunk: int) -> None:
    assert parse_citation_id(format_citation_id(doc, section, chunk)) == (doc, section, chunk)


@pytest.mark.parametrize(
    "bad",
    ["", "doc", "doc#sec", "doc#sec#x", "Doc#sec#0", "doc##0", "doc#se c#0", "doc#a#b#0"],
)
def test_malformed_citation_ids_rejected(bad: str) -> None:
    with pytest.raises(ValueError, match="citation id"):
        parse_citation_id(bad)
    with pytest.raises(ValidationError):
        GuidanceReference(reference="ICH Q1A(R2)", citation_ids=[bad])


def test_char_span_rejects_reversed_range() -> None:
    with pytest.raises(ValidationError, match="precedes"):
        CharSpan(start=10, end=3)
    assert CharSpan(start=3, end=3).end == 3


def test_models_are_frozen_and_forbid_extra() -> None:
    span = CharSpan(start=0, end=1)
    with pytest.raises(ValidationError):
        span.start = 5  # type: ignore[misc]  # frozen: assignment must fail
    with pytest.raises(ValidationError):
        CharSpan.model_validate({"start": 0, "end": 1, "page": 2})


def test_guidance_supported_action_requires_citation() -> None:
    with pytest.raises(ValidationError, match="cite at least one"):
        PlanAction(action="Run stability study", basis=ActionBasis.GUIDANCE_SUPPORTED)
    assert PlanAction(action="Submit CSR", basis=ActionBasis.FDA_EXPLICIT).citation_ids == []


def test_abstain_needs_reason_and_no_actions() -> None:
    with pytest.raises(ValidationError, match="abstain_reason"):
        RemediationOutput(status=PlanStatus.ABSTAIN)
    action = PlanAction(action="x", basis=ActionBasis.MODEL_INFERENCE)
    with pytest.raises(ValidationError, match="must not include actions"):
        RemediationOutput(status=PlanStatus.ABSTAIN, abstain_reason="redacted", actions=[action])
    ok = RemediationOutput(status=PlanStatus.ABSTAIN, abstain_reason="deficiency fully redacted")
    assert ok.actions == []


def test_non_abstain_plan_needs_an_action() -> None:
    with pytest.raises(ValidationError, match="at least one action"):
        RemediationOutput(status=PlanStatus.SUPPORTED)


def test_secondary_category_must_differ() -> None:
    with pytest.raises(ValidationError, match="must differ"):
        ClassificationMappingOutput(
            primary_category=Category.LABELING,
            secondary_category=Category.LABELING,
            confidence=0.5,
            references=[],
        )


def test_at_most_three_references() -> None:
    refs = [GuidanceReference(reference=f"ref {i}") for i in range(4)]
    with pytest.raises(ValidationError):
        ClassificationMappingOutput(
            primary_category=Category.OTHER, confidence=0.5, references=refs
        )
