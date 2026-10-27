from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from crl_bench.corpus.config import load_retrieval_config
from crl_bench.schemas import (
    _CITATION_RE,
    T4_CITATION_ID_PATTERN,
    T4_MAX_CITATIONS,
    T4_MAX_REQUEST_INDEXES,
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


def _action(**kw: Any) -> PlanAction:
    base: dict[str, Any] = {
        "action": "x",
        "basis": ActionBasis.MODEL_INFERENCE,
        "citation_ids": [],
        "addresses_requests": [],
    }
    return PlanAction(**{**base, **kw})


def test_guidance_supported_action_requires_citation() -> None:
    with pytest.raises(ValidationError, match="cite at least one"):
        PlanAction(
            action="Run stability study",
            basis=ActionBasis.GUIDANCE_SUPPORTED,
            citation_ids=[],
            addresses_requests=[],
        )
    assert _action(basis=ActionBasis.FDA_EXPLICIT).citation_ids == []


def test_abstain_needs_reason_and_no_actions() -> None:
    with pytest.raises(ValidationError, match="abstain_reason"):
        RemediationOutput(status=PlanStatus.ABSTAIN)
    action = _action()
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


def test_remediation_plan_is_bounded_at_ten_actions() -> None:
    assert (
        len(RemediationOutput(status=PlanStatus.SUPPORTED, actions=[_action()] * 10).actions) == 10
    )
    with pytest.raises(ValidationError, match="at most 10"):
        RemediationOutput(status=PlanStatus.SUPPORTED, actions=[_action()] * 11)


def test_remediation_blank_abstain_reason_is_none() -> None:
    out = RemediationOutput(status=PlanStatus.SUPPORTED, actions=[_action()], abstain_reason="  ")
    assert out.abstain_reason is None
    with pytest.raises(ValidationError, match="abstain_reason"):
        RemediationOutput(status=PlanStatus.ABSTAIN, abstain_reason="")


def test_abstain_reason_is_only_for_abstain() -> None:
    for status in (
        PlanStatus.SUPPORTED,
        PlanStatus.REQUIRES_SPONSOR_INFO,
        PlanStatus.REQUIRES_AGENCY_CLARIFICATION,
    ):
        with pytest.raises(ValidationError, match="only when status is abstain"):
            RemediationOutput(status=status, actions=[_action()], abstain_reason="why")


def test_addresses_requests_are_non_negative_and_unique() -> None:
    assert _action(addresses_requests=[0, 3]).addresses_requests == [0, 3]
    with pytest.raises(ValidationError, match="unique"):
        _action(addresses_requests=[1, 1])
    with pytest.raises(ValidationError, match=">= 0"):
        _action(addresses_requests=[-1])


def test_t4_index_arrays_are_capped_in_the_grammar_schema() -> None:
    """maxItems reaches the server grammar, so a counting loop stops at the cap (D-019)."""
    for branch in RemediationOutput.model_json_schema()["$defs"]["PlanAction"]["anyOf"]:
        props = branch["properties"]
        assert props["addresses_requests"]["maxItems"] == T4_MAX_REQUEST_INDEXES
        assert props["citation_ids"]["maxItems"] == T4_MAX_CITATIONS
    _action(addresses_requests=list(range(T4_MAX_REQUEST_INDEXES)))
    with pytest.raises(ValidationError, match="at most"):
        _action(addresses_requests=list(range(T4_MAX_REQUEST_INDEXES + 1)))


def test_t4_citation_cap_admits_every_passage_of_a_bundle() -> None:
    cfg, _ = load_retrieval_config(Path(__file__).parents[2] / "configs" / "retrieval.yaml")
    assert cfg.context.k <= T4_MAX_CITATIONS


def test_plan_action_schema_is_a_plain_anyof_that_requires_citations_for_guidance() -> None:
    """The decoding grammar cannot see validators: the rule must be in the schema (D-019)."""
    schema = RemediationOutput.model_json_schema()
    assert schema["properties"]["actions"]["items"] == {"$ref": "#/$defs/PlanAction"}
    node = schema["$defs"]["PlanAction"]
    assert set(node) == {"title", "anyOf"}  # no oneOf, discriminator or const
    guidance, other = node["anyOf"]
    required = ["action", "basis", "citation_ids", "addresses_requests"]
    for branch in (guidance, other):
        assert branch["type"] == "object"
        assert branch["additionalProperties"] is False
        assert branch["required"] == required
        assert set(branch["properties"]) == set(required)
        assert "const" not in str(branch)
        assert branch["properties"]["citation_ids"]["maxItems"] == T4_MAX_CITATIONS
        assert branch["properties"]["addresses_requests"]["maxItems"] == T4_MAX_REQUEST_INDEXES
    assert guidance["properties"]["basis"] == {"type": "string", "enum": ["guidance_supported"]}
    assert guidance["properties"]["citation_ids"]["minItems"] == 1
    assert other["properties"]["basis"] == {
        "type": "string",
        "enum": ["fda_explicit", "model_inference"],
    }
    assert "minItems" not in other["properties"]["citation_ids"]
    for branch in (guidance, other):
        assert branch["properties"]["citation_ids"]["items"] == {
            "type": "string",
            "pattern": T4_CITATION_ID_PATTERN,
        }
        assert branch["properties"]["addresses_requests"]["items"] == {
            "type": "integer",
            "minimum": 0,
        }
        assert branch["properties"]["action"]["pattern"] == r"\S"


def test_grammar_citation_pattern_is_the_citation_regex_without_groups() -> None:
    assert T4_CITATION_ID_PATTERN == r"^[a-z0-9][a-z0-9._-]*#[^#\s]+#\d+$"
    for good in ("ich-q1a-r2#2.1.4#0", "a#b#12"):
        assert re.fullmatch(T4_CITATION_ID_PATTERN, good)
        assert _CITATION_RE.fullmatch(good)
    for bad in ("a#b", "A#b#1", "a#b c#1", "a#b#x"):
        assert not re.fullmatch(T4_CITATION_ID_PATTERN, bad)
        assert not _CITATION_RE.fullmatch(bad)


def test_plan_action_branch_properties_equal_the_model_fields() -> None:
    for branch in RemediationOutput.model_json_schema()["$defs"]["PlanAction"]["anyOf"]:
        assert set(branch["properties"]) == set(PlanAction.model_fields)
        assert set(branch["required"]) == set(PlanAction.model_fields)


def test_whitespace_only_action_is_rejected_like_the_grammar_pattern() -> None:
    with pytest.raises(ValidationError):
        _action(action="   ")


def test_plan_action_requires_both_list_keys() -> None:
    for missing in ("citation_ids", "addresses_requests"):
        data = {
            "action": "x",
            "basis": "model_inference",
            "citation_ids": [],
            "addresses_requests": [],
        }
        del data[missing]
        with pytest.raises(ValidationError, match=missing):
            PlanAction.model_validate(data)
