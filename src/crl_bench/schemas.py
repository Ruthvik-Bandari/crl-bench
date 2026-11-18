"""Domain schemas: the single source of truth for data, LLM outputs, and run records.

LLM-facing JSON schemas are generated from the ``*Output`` models here (see
``crl_bench.schema_export``) and committed under ``schemas/``. CI fails if they drift.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Final, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
NonEmptyStr = Annotated[str, Field(min_length=1)]
GitSha = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]  # a pinned commit

# T4 array caps. They are maxItems in the JSON schema, which the server's grammar enforces, so a
# small model cannot loop inside an index array until max_tokens (D-019, smoke-dev-t4). A plan
# action cites at most every passage of a bundle (retrieval k = 8) and covers at most
# T4_MAX_REQUEST_INDEXES requests (the 16k smoke's T1 maximum is 8 requests per deficiency).
T4_MAX_CITATIONS: Final = 8
T4_MAX_REQUEST_INDEXES: Final = 16

# Chunk IDs look like ``ich-q1a-r2#2.1.4#0``: document, section path, chunk index.
_CITATION_RE = re.compile(r"^(?P<doc>[a-z0-9][a-z0-9._-]*)#(?P<section>[^#\s]+)#(?P<chunk>\d+)$")


# The same rule without named groups, for the T4 grammar (the shared CitationId type is left
# alone: changing it would change the T2 schema sha).
T4_CITATION_ID_PATTERN: Final = re.sub(r"\(\?P<\w+>(.*?)\)", r"\1", _CITATION_RE.pattern)


def _check_citation_id(value: str) -> str:
    if not _CITATION_RE.fullmatch(value):
        raise ValueError(f"citation id must look like 'doc#section#chunk', got {value!r}")
    return value


CitationId = Annotated[str, AfterValidator(_check_citation_id)]
DocId = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9._-]*$")]  # the doc part of an id


def parse_citation_id(value: str) -> tuple[str, str, int]:
    """Split a citation id into (document, section, chunk index)."""
    match = _CITATION_RE.fullmatch(value)
    if match is None:
        raise ValueError(f"citation id must look like 'doc#section#chunk', got {value!r}")
    return match["doc"], match["section"], int(match["chunk"])


def format_citation_id(doc: str, section: str, chunk: int) -> str:
    return _check_citation_id(f"{doc}#{section}#{chunk}")


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)


# --- Enumerations -------------------------------------------------------------------------


class SourceArchive(StrEnum):
    """Which openFDA bulk archive a letter came from (also the exposure-proxy split)."""

    APPROVED = "approved"
    UNAPPROVED = "unapproved"


class ApplicationType(StrEnum):
    NDA = "NDA"
    BLA = "BLA"


class Category(StrEnum):
    """Deficiency taxonomy v1 (proposal Section 3.5). Merges are logged in decisions.md."""

    CLINICAL_EFFICACY = "clinical_efficacy"
    CLINICAL_SAFETY = "clinical_safety"
    CLINICAL_PHARMACOLOGY = "clinical_pharmacology_biopharmaceutics"
    PRODUCT_QUALITY = "product_quality"
    FACILITY_INSPECTIONS = "facility_inspections"
    NONCLINICAL = "nonclinical"
    DEVICE_HUMAN_FACTORS = "device_human_factors"
    STUDY_CONDUCT_DATA_INTEGRITY = "study_conduct_data_integrity"
    LABELING = "labeling"
    REGULATORY_ADMINISTRATIVE = "regulatory_administrative"
    OTHER = "other"


class Task(StrEnum):
    T1_EXTRACTION = "T1"
    T2_CLASSIFICATION = "T2"
    T3_GUIDANCE_MAPPING = "T3"
    T4_REMEDIATION = "T4"


class Condition(StrEnum):
    CLOSED_BOOK = "closed_book"
    RETRIEVAL = "retrieval"
    ORACLE = "oracle"


class CitationStatus(StrEnum):
    """Resolution of a cited reference. ``unresolved`` is NOT evidence of hallucination."""

    RESOLVED = "resolved"
    AMBIGUOUS = "ambiguous"
    UNRESOLVED = "unresolved"
    VERIFIED_INVALID = "verified_invalid"


class PlanStatus(StrEnum):
    SUPPORTED = "supported"
    REQUIRES_SPONSOR_INFO = "requires_sponsor_info"
    REQUIRES_AGENCY_CLARIFICATION = "requires_agency_clarification"
    ABSTAIN = "abstain"


class ActionBasis(StrEnum):
    """Where a proposed action comes from; keeps FDA's words apart from model inference."""

    FDA_EXPLICIT = "fda_explicit"
    GUIDANCE_SUPPORTED = "guidance_supported"
    MODEL_INFERENCE = "model_inference"


# --- Source documents ---------------------------------------------------------------------


class CharSpan(_Model):
    """Half-open character range ``[start, end)`` into a letter's normalized text."""

    start: int = Field(ge=0)
    end: int = Field(ge=0)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.end < self.start:
            raise ValueError(f"span end {self.end} precedes start {self.start}")
        return self


class RedactionSpan(_Model):
    """A FOIA exemption marker found in text, e.g. ``(b)(4)``. Not an LLM output model."""

    span: CharSpan
    exemption: NonEmptyStr  # "b" + digit + optional subpart in original case: "b4", "b7C"
    raw: NonEmptyStr  # exact matched text, equal to text[span.start:span.end]


class ExclusionReason(StrEnum):
    """Why a source record is kept in the manifest but left out of the study population."""

    PLACEHOLDER = "placeholder"
    NO_TEXT = "no_text"
    NOT_COMPLETE_RESPONSE = "not_complete_response"
    DUPLICATE = "duplicate"


class SnapshotMeta(_Model):
    """One frozen download of a source dataset. Committed next to its manifest."""

    source: Literal["openfda_crl"]
    export_date: date
    url: NonEmptyStr
    archive_sha256: Sha256
    archive_bytes: int = Field(gt=0)
    downloaded_at: datetime
    record_count: int = Field(ge=0)
    included_count: int = Field(ge=0)
    # sha256 of the exact manifest bytes; a rebuild that differs means IDs or classification moved.
    manifest_sha256: Sha256


class PdfRecord(_Model):
    """One PDF from an openFDA archive, stored by content hash. Text-free."""

    file_name: NonEmptyStr
    source_archive: SourceArchive
    member_sha256: Sha256
    bytes: int = Field(gt=0)
    # Every letter (included or excluded) whose source_file_name is this PDF, sorted.
    letter_ids: list[NonEmptyStr]


class PdfArchiveInfo(_Model):
    source_archive: SourceArchive
    url: NonEmptyStr
    archive_sha256: Sha256
    archive_bytes: int = Field(gt=0)
    member_count: int = Field(ge=0)
    non_pdf_members: int = Field(ge=0)


class PdfSnapshotMeta(_Model):
    """One frozen download of the openFDA PDF archives. Committed next to its manifest."""

    source: Literal["openfda_crl_pdfs"]
    letters_export_date: date
    letters_manifest_sha256: Sha256
    archives: list[PdfArchiveInfo]
    downloaded_at: datetime
    record_count: int = Field(ge=0)
    manifest_sha256: Sha256


class GuidanceRecord(_Model):
    """One current FDA guidance document from the official catalog (metadata only)."""

    guidance_id: NonEmptyStr  # last path segment of the guidance page URL
    title: NonEmptyStr
    status: Literal["final", "draft"]
    issue_date: date | None
    docket: str | None
    center: list[str]
    office: list[str]
    communication_type: str | None
    page_url: NonEmptyStr
    pdf_url: str | None


class GuidanceCatalogMeta(_Model):
    """One frozen download of the FDA guidance catalog. Committed next to its manifest."""

    source: Literal["fda_guidance_catalog"]
    url: NonEmptyStr
    fetch_date: date
    source_sha256: Sha256
    source_bytes: int = Field(gt=0)
    downloaded_at: datetime
    record_count: int = Field(ge=0)
    final_count: int = Field(ge=0)
    draft_count: int = Field(ge=0)
    records_without_link: int = Field(ge=0)
    with_pdf_count: int = Field(ge=0)
    without_issue_date_count: int = Field(ge=0)
    manifest_sha256: Sha256


class PageText(_Model):
    """Text of one PDF page and how it was obtained. One JSONL row per page, in page order.

    ``fully_redacted`` is a provisional flag computed on the raw page text at extraction time.
    It is not authoritative: ``extract letters`` ignores it and recomputes redaction from the
    normalized page text.
    """

    pdf_sha256: Sha256
    page_no: int = Field(ge=1)
    method: Literal["text_layer", "ocr"]
    text: str
    layer_chars: int = Field(ge=0)
    # None when the page was not OCR'd.
    ocr_chars: int | None = Field(ge=0)
    image_area_ratio: float = Field(ge=0, le=1)
    fully_redacted: bool
    extractor_version: NonEmptyStr
    ocr_engine: NonEmptyStr | None


class PageSpan(_Model):
    """Where one PDF page sits in an ExtractedLetter's text."""

    page_no: int = Field(ge=1)
    span: CharSpan


class ExtractedLetter(_Model):
    """Canonical text of one included letter. Offsets elsewhere index into ``text``."""

    # Text is byte-exact: whitespace stripping would shift every offset.
    model_config = ConfigDict(str_strip_whitespace=False)

    letter_id: NonEmptyStr
    text_source: Literal["pdf", "openfda"]
    text: str
    text_sha256: Sha256
    page_spans: list[PageSpan]  # non-empty iff text_source == "pdf"
    redactions: list[RedactionSpan]
    # None means unknown: openFDA text has no page structure.
    fully_redacted_pages: list[int] | None
    extractor_version: NonEmptyStr

    @model_validator(mode="after")
    def _check_source_fields(self) -> Self:
        is_pdf = self.text_source == "pdf"
        if bool(self.page_spans) != is_pdf:
            raise ValueError("page_spans must be non-empty exactly when text_source is 'pdf'")
        if (self.fully_redacted_pages is None) == is_pdf:
            raise ValueError(
                "fully_redacted_pages must be None exactly when text_source is 'openfda'"
            )
        return self


class ExtractionQuality(_Model):
    """Text-free quality row for one included letter."""

    letter_id: NonEmptyStr
    text_source: Literal["pdf", "openfda"]
    # Hash of the canonical text (text-free anchor: gold and annotation check against this).
    text_sha256: Sha256
    chars: int = Field(ge=0)
    openfda_chars: int = Field(ge=0)
    pdf_chars: int | None = Field(ge=0)  # None unless text_source == "pdf"
    redactions: int = Field(ge=0)
    openfda_redactions: int = Field(ge=0)
    ocr_pages: int = Field(ge=0)  # pages whose chosen text came from OCR
    pages: int | None = Field(ge=1)  # None unless text_source == "pdf"
    fully_redacted_pages: int | None = Field(ge=0)  # None (unknown) when text_source == "openfda"
    usable: bool

    @model_validator(mode="after")
    def _check_source_fields(self) -> Self:
        is_pdf = self.text_source == "pdf"
        if (self.pdf_chars is not None) != is_pdf or (self.pages is not None) != is_pdf:
            raise ValueError("pdf_chars and pages must be set exactly when text_source is 'pdf'")
        if (self.fully_redacted_pages is None) == is_pdf:
            raise ValueError(
                "fully_redacted_pages must be None exactly when text_source is 'openfda'"
            )
        return self


class PlatformInfo(_Model):
    system: NonEmptyStr
    machine: NonEmptyStr
    python: NonEmptyStr


class ExtractionMeta(_Model):
    """Tool versions behind one extraction run, committed next to its quality manifest.

    Byte-for-byte reproduction needs the same Tesseract, traineddata, PDFium build and OS.
    No timestamps, so rerunning on unchanged inputs rewrites identical bytes.
    """

    letters_export_date: date
    pages_extractor_version: NonEmptyStr
    letters_extractor_version: NonEmptyStr
    ocr_engines: list[NonEmptyStr]  # sorted distinct non-null ocr_engine of the pages used
    pypdfium2_version: NonEmptyStr
    pdfium_version: NonEmptyStr
    tessdata_sha256: Sha256 | None  # eng.traineddata; None when it cannot be located
    platform: PlatformInfo
    manifest_sha256: Sha256  # the quality manifest this meta describes


class LetterRecord(_Model):
    """Metadata for one letter in a snapshot. Text lives outside git; its hash is here."""

    letter_id: NonEmptyStr
    source_archive: SourceArchive
    source_file_name: NonEmptyStr
    letter_date: date | None
    letter_type: str | None
    application_numbers: list[NonEmptyStr]  # sorted unique base numbers, e.g. "NDA 210854"
    # Full normalized values that carried a qualifier, e.g. "NDA 210854/S-05".
    application_qualifiers: list[NonEmptyStr] = Field(default_factory=list)
    application_type: ApplicationType | None
    company_name: str | None
    # Groups resubmissions and multi-application letters so splits and the bootstrap
    # never separate related letters.
    family_id: NonEmptyStr
    text_sha256: Sha256 | None
    text_chars: int = Field(ge=0)
    exclusion: ExclusionReason | None = None
    duplicate_of: NonEmptyStr | None = None  # kept letter_id when exclusion == duplicate


# --- LLM outputs (JSON schemas generated from these) --------------------------------------


class ExtractedDeficiency(_Model):
    quote: NonEmptyStr = Field(description="Verbatim text of the deficiency from the letter.")
    summary: NonEmptyStr = Field(description="One-sentence summary.")
    fda_requests: list[NonEmptyStr] = Field(
        default_factory=list,
        description="Each distinct action FDA explicitly asks for, in FDA's words.",
    )


class ExtractionOutput(_Model):
    """T1: all deficiencies in a letter; boilerplate excluded."""

    deficiencies: list[ExtractedDeficiency]
    abstain_reason: str | None = Field(
        default=None,
        description="One sentence on why nothing could be extracted (unreadable or not a CRL).",
    )

    @field_validator("abstain_reason", mode="before")
    @classmethod
    def _blank_abstain_is_none(cls, v: object) -> object:
        """Local models emit "" for "no reason"; that means None."""
        return None if isinstance(v, str) and not v.strip() else v


class GuidanceReference(_Model):
    reference: NonEmptyStr = Field(
        description="FDA guidance title, ICH code (e.g. 'ICH Q1A(R2)'), or CFR section."
    )
    citation_ids: list[CitationId] = Field(
        default_factory=list,
        description="Supporting passage IDs; must be IDs supplied in the prompt.",
    )


class ClassificationMappingOutput(_Model):
    """T2 + T3 in one call."""

    primary_category: Category
    secondary_category: Category | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    references: list[GuidanceReference] = Field(max_length=3)
    abstain_reason: str | None = Field(
        default=None,
        description="One sentence on why not classifiable; needs confidence <= 0.2.",
    )

    @field_validator("abstain_reason", mode="before")
    @classmethod
    def _blank_abstain_is_none(cls, v: object) -> object:
        """Local models emit "" for "no reason"; that means None."""
        return None if isinstance(v, str) and not v.strip() else v

    @model_validator(mode="after")
    def _distinct_categories(self) -> Self:
        if self.secondary_category == self.primary_category:
            raise ValueError("secondary_category must differ from primary_category")
        return self

    @model_validator(mode="after")
    def _abstain_low_confidence(self) -> Self:
        if self.abstain_reason is not None and self.confidence > 0.2:
            raise ValueError("abstain_reason is non-null, so confidence must be <= 0.2")
        return self


def _plan_action_schema(schema: dict[str, Any]) -> None:
    """Express "guidance_supported needs a citation" in the JSON schema itself.

    The server compiles this schema into a decoding grammar, which cannot see a Pydantic
    validator: with an optional ``citation_ids`` the decoder simply omitted it (31 of 34 T4 plan
    failures in the retrieval condition, D-019). So the action is a plain ``anyOf`` of two
    branches, each pinning ``basis`` with an ``enum`` (no ``const``, ``oneOf`` or discriminator,
    which grammar compilers support unevenly) and both requiring every key.
    """
    props: dict[str, Any] = schema["properties"]
    keys = ["action", "basis", "citation_ids", "addresses_requests"]
    if sorted(props) != sorted(keys):
        raise RuntimeError(
            f"PlanAction fields changed: update _plan_action_schema ({sorted(props)})"
        )

    def branch(title: str, values: list[str], min_items: int) -> dict[str, Any]:
        branch_props: dict[str, Any] = {k: dict(v) for k, v in props.items()}
        branch_props["basis"] = {"type": "string", "enum": values}
        branch_props["action"]["pattern"] = r"\S"  # whitespace-only text fails the grammar too
        citations = branch_props["citation_ids"]
        citations["items"] = {**citations["items"], "pattern": T4_CITATION_ID_PATTERN}
        if min_items:
            citations["minItems"] = min_items
        branch_props["addresses_requests"]["items"] = {
            **branch_props["addresses_requests"]["items"],
            "minimum": 0,
        }
        return {
            "type": "object",
            "title": title,
            "additionalProperties": False,
            "properties": branch_props,
            "required": keys,
        }

    schema.clear()
    schema["title"] = "PlanAction"
    schema["anyOf"] = [
        branch("GuidanceAction", [ActionBasis.GUIDANCE_SUPPORTED.value], 1),
        branch(
            "OtherAction",
            [ActionBasis.FDA_EXPLICIT.value, ActionBasis.MODEL_INFERENCE.value],
            0,
        ),
    ]


class PlanAction(_Model):
    """One plan action. citation_ids and addresses_requests are required keys (an empty list is
    allowed), so a grammar-constrained decoder always emits them; the exported schema is the
    anyOf built by ``_plan_action_schema``."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra=_plan_action_schema,
    )

    action: NonEmptyStr
    basis: ActionBasis
    citation_ids: list[CitationId] = Field(
        max_length=T4_MAX_CITATIONS,
        description="Passage IDs that support this action; at least one for guidance_supported.",
    )
    addresses_requests: list[int] = Field(
        max_length=T4_MAX_REQUEST_INDEXES,
        description="Zero-based indexes into the deficiency's fda_requests this action covers.",
    )

    @field_validator("addresses_requests")
    @classmethod
    def _request_indexes(cls, v: list[int]) -> list[int]:
        """Non-negative and unique. The upper bound depends on the request count, which the
        schema cannot know; the scorer counts an out-of-range index as invalid."""
        if any(i < 0 for i in v):
            raise ValueError("addresses_requests indexes must be >= 0")
        if len(set(v)) != len(v):
            raise ValueError("addresses_requests indexes must be unique")
        return v

    @model_validator(mode="after")
    def _guidance_needs_citation(self) -> Self:
        if self.basis is ActionBasis.GUIDANCE_SUPPORTED and not self.citation_ids:
            raise ValueError("guidance_supported actions must cite at least one passage")
        return self


def _remediation_schema(schema: dict[str, Any]) -> None:
    """Express the status/abstain rules of ``RemediationOutput`` in the JSON schema itself.

    Like ``_plan_action_schema``: the decoding grammar cannot see ``_status_consistent``, so the
    schema is a plain ``anyOf`` of an abstain branch (no actions, a non-blank reason) and an
    active branch (1..10 actions, null reason). ``status`` is an ``enum`` in each (no ``const``,
    ``oneOf`` or discriminator) and every branch requires all keys so the decoder always emits
    them. ``$defs`` stays at the top level, so ``#/$defs/PlanAction`` still resolves.
    """
    props: dict[str, Any] = schema["properties"]
    keys = ["status", "actions", "assumptions", "missing_information", "abstain_reason"]
    if sorted(props) != sorted(keys):
        raise RuntimeError(
            f"RemediationOutput fields changed: update _remediation_schema ({sorted(props)})"
        )
    actions = props["actions"]

    def branch(
        title: str, statuses: list[str], reason: dict[str, Any], min_items: int, max_items: int
    ) -> dict[str, Any]:
        branch_props: dict[str, Any] = {k: dict(v) for k, v in props.items()}
        branch_props["status"] = {"type": "string", "enum": statuses}
        branch_props["actions"] = {
            "type": "array",
            "items": actions["items"],
            "maxItems": max_items,
            **({"minItems": min_items} if min_items else {}),
        }
        branch_props["abstain_reason"] = reason
        return {
            "type": "object",
            "title": title,
            "additionalProperties": False,
            "properties": branch_props,
            "required": keys,
        }

    title, description = schema["title"], schema["description"]
    schema.clear()  # pydantic attaches the top-level $defs after this hook runs
    schema["title"] = title
    schema["description"] = description
    schema["anyOf"] = [
        branch(
            "AbstainPlan",
            [PlanStatus.ABSTAIN.value],
            {"type": "string", "minLength": 1, "pattern": r"\S"},
            0,
            0,
        ),
        branch(
            "ActivePlan",
            [s.value for s in PlanStatus if s is not PlanStatus.ABSTAIN],
            {"type": "null"},
            1,
            10,
        ),
    ]


class RemediationOutput(_Model):
    """T4: remediation plan. No fixed step count; abstention is a valid answer.

    The exported schema is the anyOf built by ``_remediation_schema``; every key is required in
    it (an empty list or null when nothing applies), while Python keeps the defaults."""

    model_config = ConfigDict(json_schema_extra=_remediation_schema)

    status: PlanStatus
    actions: list[PlanAction] = Field(default_factory=list, max_length=10)
    assumptions: list[NonEmptyStr] = Field(default_factory=list)
    missing_information: list[NonEmptyStr] = Field(default_factory=list)
    abstain_reason: str | None = None

    @field_validator("abstain_reason", mode="before")
    @classmethod
    def _blank_abstain_is_none(cls, v: object) -> object:
        """Local models emit "" for "no reason"; that means None."""
        return None if isinstance(v, str) and not v.strip() else v

    @model_validator(mode="after")
    def _status_consistent(self) -> Self:
        if self.status is not PlanStatus.ABSTAIN and self.abstain_reason is not None:
            raise ValueError("abstain_reason is allowed only when status is abstain")
        if self.status is PlanStatus.ABSTAIN:
            if not self.abstain_reason:
                raise ValueError("abstain requires abstain_reason")
            if self.actions:
                raise ValueError("abstain must not include actions")
        elif not self.actions:
            raise ValueError(f"status {self.status.value!r} requires at least one action")
        return self


LLM_OUTPUT_MODELS: dict[Task, type[BaseModel]] = {
    Task.T1_EXTRACTION: ExtractionOutput,
    Task.T2_CLASSIFICATION: ClassificationMappingOutput,
    Task.T3_GUIDANCE_MAPPING: ClassificationMappingOutput,
    Task.T4_REMEDIATION: RemediationOutput,
}


# --- Run records --------------------------------------------------------------------------


class RunKey(_Model):
    """Everything that determines one model call. ``trial_id`` keeps repeats independent."""

    task: Task
    condition: Condition
    item_id: NonEmptyStr
    model: NonEmptyStr
    model_version: NonEmptyStr
    prompt_sha256: Sha256
    input_sha256: Sha256
    # sha256 of the canonical JSON of the output schema, the JSON mode and the schema/repair
    # wording the runner adds to the prompt: changing any of them must not reuse a cached answer.
    output_schema_sha256: Sha256
    params: dict[str, float | int | str | bool | None] = Field(default_factory=dict)
    trial_id: int = Field(ge=0)


class RunRecord(_Model):
    key: RunKey
    cache_key: Sha256
    status: Literal["ok", "format_failure", "refusal", "error"]
    raw_response: str | None = None
    repaired: bool = False
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0)
    error_reason: str | None = None  # why status is error/refusal/format_failure, when known
    # Reproducibility metadata, deliberately not part of the key.
    model_digest_full: str | None = None  # full sha256 of the served weights (Ollama /api/tags)
    server_version: str | None = None  # Ollama GET /api/version, vLLM GET /version
    code_sha: str | None = None  # git rev-parse HEAD at run start; None outside a git checkout
    started_at: datetime
    finished_at: datetime


class CfrCatalogRow(_Model):
    """Whether a CFR section exists as of a letter date. One row per (section_id, as_of)."""

    section_id: NonEmptyStr  # e.g. "314.110" (title 21)
    as_of: date  # the date asked about (a letter date), not the eCFR version date
    clamped: bool  # as_of precedes the earliest available eCFR history
    exists: bool | None  # None: clamped and absent from the earliest history (unknown)
    heading: str | None  # section heading when the text was fetched
    xml_sha256: Sha256 | None  # sha256 of the section XML; None when the text was not fetched


class CfrCatalogMeta(_Model):
    """One frozen eCFR existence catalog. Committed next to its manifest."""

    source: Literal["ecfr_versioner"]
    letters_export_date: date
    fetch_date: date
    parts: list[int]  # the parts the store covers; a section in any other part is never invalid
    earliest_history: date
    versions_sha256: dict[str, Sha256]  # part -> sha256 of the versions response
    sections_cited: int = Field(ge=0)  # distinct sections cited by the letters, any part
    sections_needed: int = Field(ge=0)  # distinct cited sections lying in ``parts``
    record_count: int = Field(ge=0)
    exists_count: int = Field(ge=0)
    absent_count: int = Field(ge=0)
    unknown_count: int = Field(ge=0)
    clamped_count: int = Field(ge=0)
    texts_fetched: int = Field(ge=0)  # distinct (section, version date) texts fetched
    manifest_sha256: Sha256


class IchRecord(_Model):
    """One ICH guideline; ``verified`` means its PDF passed the live check."""

    code: NonEmptyStr  # normalised, e.g. "Q1A(R2)"
    family: Literal["Q", "E", "S", "M"]
    title: NonEmptyStr
    version: str | None  # revision token such as "R2"; None when the code has no revision
    pdf_url: str | None  # the URL that passed verification; None when none did
    pdf_sha256: Sha256 | None
    verified: bool


class IchCatalogMeta(_Model):
    """One frozen ICH catalog. Committed next to its manifest."""

    source: Literal["ich_seed"]
    discovery: NonEmptyStr  # how the list was obtained, and why the admin API was not used
    seed_sha256: Sha256
    fetch_date: date
    letters_export_date: date
    cited_codes: list[NonEmptyStr]  # normalised codes cited by the letters, as written
    record_count: int = Field(ge=0)
    verified_count: int = Field(ge=0)
    unverified: dict[str, str]  # code -> why verification failed
    manifest_sha256: Sha256


class RawReference(_Model):
    """A citation found in text, before resolution. ``raw`` equals ``text[span.start:span.end]``."""

    kind: Literal["cfr", "ich", "fda_guidance", "statute"]
    span: CharSpan
    raw: str = Field(min_length=1, max_length=120)  # storage copy, clipped to 120 characters
    # The full extracted citation (never clipped, never serialized): the resolver matches on it.
    match_text: str | None = Field(default=None, exclude=True)
    # True for a bare number joined to a preceding CFR citation ("21 CFR 210.3 and 211.22").
    continuation: bool = False


class ResolvedReference(_Model):
    """A reference with its D-003 status. ``unresolved`` is NOT evidence of hallucination."""

    ref: RawReference
    status: CitationStatus
    targets: list[str]  # catalog ids: all candidates when ambiguous, the one match when resolved
    reason: str


class LetterReference(ResolvedReference):
    """One row of the committed reference inventory: a resolved reference and its letter."""

    letter_id: NonEmptyStr


class ReferencesMeta(_Model):
    """Inputs and outputs of one frozen reference inventory. Committed next to its manifest.

    A change in any pinned input catalog makes ``references letters`` refuse until the
    snapshot is deliberately re-frozen. No timestamps.
    """

    letters_export_date: date
    letters_manifest_sha256: Sha256  # the openFDA letters manifest (letter ids and dates)
    extraction_meta_sha256: Sha256  # sha256 of the extraction meta file
    guidance_manifest_sha256: Sha256
    cfr_manifest_sha256: Sha256
    ecfr_versions_sha256: dict[str, Sha256]  # part -> sha256 of the eCFR versions response
    ich_manifest_sha256: Sha256
    letter_count: int = Field(ge=0)
    record_count: int = Field(ge=0)
    manifest_sha256: Sha256


# --- Gold annotations (human labels; never produced by code) --------------------------------

ReferenceSource = Literal["named_in_letter", "annotator_chosen"]
# ``ai_suggested`` (D-024) marks a reference taken verbatim from the claude-assist-v1 suggestions of
# a SILVER file: no annotator accepted, edited or added it, so none of the other three is true.
ReferenceOrigin = Literal[
    "prediction_accepted", "prediction_edited", "annotator_added", "ai_suggested"
]
# SILVER (D-024) is a machine annotator: AI-assisted silver labels, never a human or expert alias.
# AI1 and AI2 (D-024 amendment) are the two blind AI re-annotators of the check letters.
AnnotatorAlias = Literal["A1", "A2", "SILVER", "AI1", "AI2"]


class GoldReference(_Model):
    """One governing reference on a gold deficiency, with its resolver result (D-003)."""

    text: NonEmptyStr
    source: ReferenceSource
    origin: ReferenceOrigin  # computed by the import, never entered by the annotator
    status: CitationStatus
    targets: list[str]


class GoldFdaRequest(_Model):
    """One ask, a span inside its deficiency. ``quote == text[span.start:span.end]``."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=False)

    span: CharSpan
    quote: NonEmptyStr


class GoldDeficiency(_Model):
    """One human-labeled deficiency. ``quote == text[span.start:span.end]`` (codebook section 2)."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=False)

    span: CharSpan
    quote: NonEmptyStr
    primary_category: Category
    secondary_category: Category | None = None
    unreadable: bool = False
    references: Annotated[list[GoldReference], Field(max_length=3)] = Field(default_factory=list)
    fda_requests: list[GoldFdaRequest] = Field(default_factory=list)
    note: str = ""
    # Predicted references the annotator deleted or replaced (audit; computed by the import).
    rejected_predictions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.secondary_category == self.primary_category:
            raise ValueError("secondary_category must differ from primary_category")
        for req in self.fda_requests:
            if req.span.start < self.span.start or req.span.end > self.span.end:
                raise ValueError("fda_request must lie inside its deficiency span")
        return self


class GoldLetter(_Model):
    """One annotator's gold labels for one letter. Only the alias identifies the annotator."""

    letter_id: NonEmptyStr
    text_sha256: Sha256
    annotator: AnnotatorAlias
    deficiencies: list[GoldDeficiency]  # in letter order; item ids are ``<letter_id>#d<idx>``
    abstain_note: str | None = None


# --- Retrieval corpus and configuration (PR 6) ---------------------------------------------

CorpusKind = Literal["cfr", "ich", "fda_guidance"]
CorpusProfile = Literal["full", "focused"]
ValidFromSource = Literal["ecfr_version", "ich_step4_page1", "ich_dates_yaml", "catalog_issue_date"]
_VALID_FROM_SOURCES: dict[str, frozenset[str]] = {
    "cfr": frozenset({"ecfr_version"}),
    "ich": frozenset({"ich_step4_page1", "ich_dates_yaml"}),
    "fda_guidance": frozenset({"catalog_issue_date"}),
}


class CorpusDoc(_Model):
    """One retrievable document: a CFR section version, an ICH guideline or an FDA guidance.

    Point-in-time fields: eCFR ``valid_from`` is the version date and ``valid_to`` the next
    version's date. ICH ``valid_from`` is the Step 4 (or adoption) date (``None`` when undated,
    never eligible) and ``valid_to`` the next revision's date in its supersession chain
    (``None`` for the newest revision and for addenda, which supersede nothing). Guidance has
    ``valid_from = None`` (date unknown, eligible for every letter, controller ruling R2) and
    the catalog issue date lives in ``version``.
    """

    doc_id: DocId
    kind: CorpusKind
    source_id: NonEmptyStr  # "314.50" | "Q1A(R2)" | guidance_id
    version: NonEmptyStr  # eCFR version date iso | ICH revision | issue_date iso
    target_ids: list[NonEmptyStr]  # resolver namespace: "21 CFR 314.50", "Q1A(R2)", guidance_id
    title: str
    url: str
    source_sha256: Sha256
    valid_from: date | None
    valid_from_source: ValidFromSource
    valid_to: date | None = None
    pages: int | None = Field(default=None, ge=1)
    text_sha256: Sha256
    chunk_count: int = Field(ge=0)
    extractor: NonEmptyStr
    line_numbered: bool = False  # a draft with margin line numbers: the index view strips them

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.valid_from_source not in _VALID_FROM_SOURCES[self.kind]:
            raise ValueError(
                f"valid_from_source {self.valid_from_source!r} invalid for {self.kind}"
            )
        if self.valid_from and self.valid_to and self.valid_to <= self.valid_from:
            raise ValueError("valid_to must be after valid_from")
        if self.kind == "fda_guidance" and (self.valid_from or self.valid_to):
            raise ValueError("fda_guidance carries no validity dates (ruling R2)")
        if self.kind == "ich" and self.valid_to is not None and self.valid_from is None:
            raise ValueError("an ich valid_to needs a valid_from")
        if self.kind == "cfr" and self.valid_from is None:
            raise ValueError("cfr documents need a version date")
        return self


SkipReason = Literal["no_alpha_token", "too_short", "numeral_only", "boilerplate"]


class Chunk(_Model):
    """One chunk of a document's normalized text. Offsets index that text; no text is stored.

    ``indexable`` is False (with a ``skip_reason``) for junk the retriever should not rank:
    the chunk keeps its id and offsets, so citations and the frozen manifest stay stable.
    """

    chunk_id: CitationId
    doc_id: DocId
    section_path: NonEmptyStr
    chunk_index: int = Field(ge=0)
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    cfr_paragraph: str | None = None
    approx_tokens: int = Field(ge=0)
    text_sha256: Sha256
    indexable: bool = True
    skip_reason: SkipReason | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.indexable != (self.skip_reason is None):
            raise ValueError("skip_reason is set exactly when indexable is False")
        if parse_citation_id(self.chunk_id) != (self.doc_id, self.section_path, self.chunk_index):
            raise ValueError("chunk_id must equal doc_id#section_path#chunk_index")
        if self.end < self.start:
            raise ValueError("end must not precede start")
        if (self.page_start is None) != (self.page_end is None):
            raise ValueError("page_start and page_end are set together")
        if (
            self.page_start is not None
            and self.page_end is not None
            and self.page_end < self.page_start
        ):
            raise ValueError("page_end must not precede page_start")
        return self


class CorpusMeta(_Model):
    """Provenance of one built corpus. Committed text-free next to the manifests."""

    version: NonEmptyStr
    profile: CorpusProfile
    inputs_sha256: dict[str, Sha256]  # guidance, ich, cfr catalogs and eCFR versions
    config_sha256: Sha256  # sha256 of the canonical JSON of the ``chunking`` config section
    chunker_version: NonEmptyStr
    doc_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    counts_by_kind: dict[CorpusKind, int]
    missing: list[str] = Field(default_factory=list)
    docs_manifest_sha256: Sha256
    chunks_manifest_sha256: Sha256

    @model_validator(mode="after")
    def _check(self) -> Self:
        if sum(self.counts_by_kind.values()) != self.doc_count:
            raise ValueError("counts_by_kind must sum to doc_count")
        return self


class CorpusSection(_Model):
    profile: CorpusProfile = "full"  # ruling R1
    guidance_total: int = Field(default=150, ge=0)  # "focused" profile only
    distractor_seed: int = 20261011


class ChunkingSection(_Model):
    max_approx_tokens: int = Field(default=400, ge=1)
    min_approx_tokens: int = Field(default=40, ge=0)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.min_approx_tokens >= self.max_approx_tokens:
            raise ValueError("min_approx_tokens must be below max_approx_tokens")
        return self


class PitSection(_Model):
    cfr_clamp: bool = True  # ruling R3
    strict_guidance: bool = False  # True: exclude anachronistic guidance (R2 sensitivity)


class Bm25Section(_Model):
    k1: float = Field(default=1.5, gt=0)
    b: float = Field(default=0.75, ge=0, le=1)
    stemmer: Literal["english"] = "english"
    stopwords: Literal["en"] = "en"


def _check_pinned(revision: str | None, weights_sha256: str | None) -> None:
    if revision is not None and weights_sha256 is None:
        raise ValueError("a pinned revision needs weights_sha256 (never load unpinned weights)")


class DenseSection(_Model):
    model: NonEmptyStr = "BAAI/bge-m3"
    revision: GitSha | None = "5617a9f61b028005a4858fdac845db406aefb181"
    weights_file: NonEmptyStr = "pytorch_model.bin"
    weights_sha256: Sha256 | None = (
        "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38"
    )
    max_seq_length: int = Field(default=1024, ge=1)
    batch: int = Field(default=16, ge=1)
    dtype: Literal["float32"] = "float32"

    @model_validator(mode="after")
    def _check(self) -> Self:
        _check_pinned(self.revision, self.weights_sha256)
        return self


class HybridSection(_Model):
    depth: int = Field(default=100, ge=1)
    rrf_k: int = Field(default=60, ge=1)


class RerankSection(_Model):
    enabled: bool = False
    model: NonEmptyStr = "BAAI/bge-reranker-v2-m3"
    revision: GitSha | None = None
    weights_sha256: Sha256 | None = None
    depth: int = Field(default=50, ge=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        _check_pinned(self.revision, self.weights_sha256)
        if self.enabled and (self.revision is None or self.weights_sha256 is None):
            raise ValueError("rerank.enabled needs revision and weights_sha256")
        return self


class ContextSection(_Model):
    k: int = Field(default=8, ge=1)
    max_gold: int = Field(default=3, ge=0)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.max_gold > self.k:
            raise ValueError("max_gold must not exceed k")
        return self


class M1Section(_Model):
    k: int = Field(default=8, ge=1)
    threshold: int = Field(default=8, ge=0)
    query_seed: int = 20261011


class RetrievalConfig(_Model):
    """``configs/retrieval.yaml``: every retrieval knob and seed, validated and hashed.

    ``hybrid.depth`` must cover the deep search both condition contexts share
    (``context.k + context.max_gold + 8``), so RETRIEVAL and ORACLE start from one list.
    """

    corpus: CorpusSection = CorpusSection()
    chunking: ChunkingSection = ChunkingSection()
    pit: PitSection = PitSection()
    bm25: Bm25Section = Bm25Section()
    dense: DenseSection = DenseSection()
    hybrid: HybridSection = HybridSection()
    rerank: RerankSection = RerankSection()
    context: ContextSection = ContextSection()
    m1: M1Section = M1Section()

    @model_validator(mode="after")
    def _depth(self) -> Self:
        need = self.context.k + self.context.max_gold + 8
        if self.hybrid.depth < need:
            raise ValueError(
                f"hybrid.depth {self.hybrid.depth} is below context.k + max_gold + 8 = {need}"
            )
        return self


class PassageRef(_Model):
    """One passage shown to the model: ids and flags only, never text."""

    chunk_id: CitationId
    is_gold: bool | None = None  # ORACLE only (None in RETRIEVAL: gold is not known there)
    retriever_rank: int | None = Field(default=None, ge=1)  # rank in the unrestricted search
    # Metadata for analysis, never shown to the model (rulings R2, R3).
    anachronistic: bool = False
    clamped: bool = False


class CutTarget(_Model):
    """A gold target the ORACLE did not apply, with why."""

    target: NonEmptyStr
    reason: Literal["beyond_max_gold", "nothing_to_displace"]


class ContextBundle(_Model):
    """The passages of one RETRIEVAL or ORACLE item, in presentation order. Text-free."""

    item_id: NonEmptyStr
    condition: Condition
    letter_date: date
    query_sha256: Sha256
    passages: list[PassageRef]
    order_seed: Sha256  # sha256 of the item id; the same permutation rule in both conditions
    corpus_version: NonEmptyStr
    chunk_manifest_sha256: Sha256 | None = None  # the store's chunk manifest; None: synthetic
    retrieval_config_sha256: Sha256  # context-relevant config sections only
    # Which retriever ranked the passages (``Retriever.name``). Not in the config hash, so run keys
    # do not change; None on bundles frozen before this field existed.
    retriever: NonEmptyStr | None = None
    gold_unavailable: list[str] = Field(default_factory=list)  # gold targets with no eligible chunk
    # ORACLE (R6): chunks inserted for uncovered gold, the passages they displaced, gold targets
    # not applied (beyond max_gold, or nothing non-gold left to displace), approx token total.
    inserted_gold: list[str] = Field(default_factory=list)
    displaced: list[str] = Field(default_factory=list)
    cut_targets: list[CutTarget] = Field(default_factory=list)
    passage_tokens: int = Field(default=0, ge=0)
    # sha256 of the canonical JSON of the item's rendered input fields (the quote and the passage
    # block), i.e. what the run key's ``input_sha256`` will be; None for a hand-made bundle.
    input_sha256: Sha256 | None = None

    @property
    def passage_ids(self) -> list[str]:
        return [p.chunk_id for p in self.passages]


class DenseIndexMeta(_Model):
    """Provenance of one dense embedding index. Committed text-free (no vectors, no text)."""

    corpus_version: NonEmptyStr
    model: NonEmptyStr
    revision: GitSha
    weights_sha256: Sha256
    sentence_transformers: NonEmptyStr
    transformers: NonEmptyStr
    torch: NonEmptyStr
    device: NonEmptyStr
    dtype: Literal["float32"]
    max_seq_length: int = Field(ge=1)
    batch: int = Field(ge=1)
    chunk_manifest_sha256: Sha256
    config_sha256: Sha256  # the retrieval.yaml the index was built under
    chunk_ids_sha256: Sha256  # sha256 of the newline-joined, sorted indexed chunk ids
    index_texts_sha256: Sha256  # sha256 of the newline-joined index views that were embedded
    embeddings_sha256: Sha256
    shape: tuple[int, int]
    encode_seconds: float = Field(ge=0)  # summed over every (resumed) session
    chunks_per_second: float = Field(ge=0)


# --- Run matrix (PR 7) --------------------------------------------------------------------


class MatrixPrompts(_Model):
    """Prompt names (``prompts/<name>.md``) a matrix runs with."""

    T1: NonEmptyStr = "t1_extraction.v2"
    T2_closed: NonEmptyStr = "t2t3_classify_map_closed.v1"
    T2_rag: NonEmptyStr = "t2t3_classify_map_rag.v1"
    T4_closed: NonEmptyStr = "t4_remediation_closed.v1"
    T4_rag: NonEmptyStr = "t4_remediation_rag.v1"


def _duplicates(items: list[str]) -> set[str]:
    return {x for x in items if items.count(x) > 1}


class RunMatrix(_Model):
    """One named experiment matrix (``configs/runs.yaml``).

    ``T2`` is the single T2+T3 call (D-015). T1 is always closed-book; ``conditions`` apply to
    T2. ORACLE runs on gold inputs only (C13). ``t23_inputs``: ``gold`` = ``<letter>#g<idx>``
    items, ``model`` = ``<letter>#d<idx>`` items from the cached T1 output.
    """

    name: NonEmptyStr
    split: Literal["dev", "test"]
    letters: Literal["pilot", "gold", "all", "sample", "unannotated"]
    gold: NonEmptyStr | None = None  # frozen gold version (test: required)
    dev_gold: Path | None = None  # unfrozen dev annotation file (dev only)
    allow_unannotated_dev: bool = False  # C3: lets ``letters: all`` through
    tasks: list[Literal["T1", "T2", "T4"]] = Field(min_length=1)
    t23_inputs: list[Literal["gold", "model"]] = Field(min_length=1)
    conditions: list[Condition] = Field(min_length=1)
    models: list[NonEmptyStr] = Field(min_length=1)
    trials: int = Field(ge=1)
    prompts: MatrixPrompts = MatrixPrompts()
    corpus: NonEmptyStr | None = None
    retriever: Literal["bm25", "dense", "hybrid"] = "hybrid"

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.split == "test" and self.letters in ("pilot", "gold", "all"):
            raise ValueError(f"test split cannot use letters: {self.letters}")
        if self.split == "dev" and self.letters in ("sample", "unannotated"):
            raise ValueError(f"dev split cannot use letters: {self.letters}")
        if self.letters == "all" and not self.allow_unannotated_dev:
            raise ValueError("letters: all needs allow_unannotated_dev (C3); use pilot or gold")
        if self.split == "test" and self.gold is None:
            raise ValueError("a test matrix needs a frozen gold version")
        if self.split == "test" and self.dev_gold is not None:
            raise ValueError("dev_gold is dev only")
        if self.letters == "gold" and (self.gold is None) == (self.dev_gold is None):
            raise ValueError("letters: gold needs exactly one of gold and dev_gold")
        if "gold" in self.t23_inputs and self.letters not in ("gold", "sample"):
            raise ValueError("gold inputs need letters: gold (dev) or sample (test)")
        if set(self.conditions) != {Condition.CLOSED_BOOK} and self.corpus is None:
            raise ValueError("retrieval and oracle conditions need a corpus version")
        if Condition.ORACLE in self.conditions and "gold" not in self.t23_inputs:
            raise ValueError("oracle runs on gold inputs only (C13): add gold to t23_inputs")
        if len(set(self.conditions)) != len(self.conditions):
            raise ValueError("duplicate conditions")
        if len(set(self.models)) != len(self.models):
            raise ValueError(f"duplicate model aliases: {sorted(_duplicates(self.models))}")
        return self


class ContextsMeta(_Model):
    """Provenance of one frozen contexts file (``contexts-*.meta.json``). Text-free, no clock."""

    corpus_version: NonEmptyStr
    corpus_meta_sha256: Sha256
    chunk_manifest_sha256: Sha256
    docs_manifest_sha256: Sha256
    index_meta_sha256: Sha256 | None  # the dense index meta; None for BM25-only
    index_view_version: NonEmptyStr
    retriever: Literal["bm25", "dense", "hybrid"]
    retrieval_config_sha256: Sha256  # the context-relevant sections (as in each bundle)
    retrieval_config_file_sha256: Sha256  # the whole configs/retrieval.yaml bytes
    condition: Condition
    split: Literal["dev", "test"]
    inputs: Literal["g", "d"]
    model: NonEmptyStr | None  # the model whose T1 output made the #d items; None for #g
    items_source: NonEmptyStr  # e.g. "dev-gold:<file>", "gold:v1:test", "t1-cache:<model>@<ver>"
    n_items: int = Field(ge=0)
    bundles_sha256: Sha256  # sha256 of the bundles file bytes
    # item id -> why it has no bundle (text-free, e.g. a quote that is only redactions); the run
    # shows these items as skipped with this reason. Omitted from the file when empty.
    skipped: dict[str, NonEmptyStr] = Field(default_factory=dict)


# --- Support verifier ---------------------------------------------------------------------


class VerifierConfig(_Model):
    """``configs/verifier.yaml``: the pinned support verifier (MiniCheck, C-4). Weights are
    checked against ``weights_sha256`` before anything is loaded."""

    model: NonEmptyStr
    revision: GitSha
    weights_sha256: Sha256
    weights_file: NonEmptyStr
    weights_bytes: int | None = Field(default=None, ge=1)  # informational: the pin command's size
    input_format: Literal["minicheck-ft5-v1"] = "minicheck-ft5-v1"
    max_input_length: int = Field(default=2048, ge=1)
    chunk_words: int = Field(default=500, ge=1)
    dtype: Literal["float32"] = "float32"
    batch: int = Field(default=8, ge=1)
    device: NonEmptyStr = "auto"
    threshold_grid_step: float = Field(default=0.01, gt=0, le=0.5)


class SupportScoreRecord(_Model):
    """One cached (premise, claim) support score. Text-free: shas only. ``n_chunks`` is the
    number of 500-word windows the premise was scored in (the score is their max);
    ``truncated`` is set by a verifier that had to cut its input."""

    cache_key: Sha256
    verifier_version: NonEmptyStr
    config_sha256: Sha256
    premise_sha256: Sha256
    claim_sha256: Sha256
    score: float = Field(ge=0.0, le=1.0)
    n_chunks: int = Field(ge=1)
    truncated: bool = False


class ThresholdLock(_Model):
    """``data/manifests/verifier-threshold-<devset>.json``: the verifier threshold fitted on the
    human-labelled dev set (D-007) and everything that pins it. The one definition both the
    writer (``verify threshold``) and the reader (``score remediation``) use."""

    devset: NonEmptyStr  # the dev set label, e.g. "v1" or "v1-smoke"
    tau: float = Field(gt=0.0, lt=1.0)
    grid_step: float = Field(gt=0, le=0.5)
    verifier_version: NonEmptyStr
    config_sha256: Sha256
    devset_manifest_sha256: Sha256
    labels_sha256: Sha256  # the R1 label sheet
    labels_r2_sha256: Sha256 | None  # the R2 sheet; None when there is none (no kappa)
    n_units: int = Field(ge=2)
    n_supported: int = Field(ge=1)
    n_not_supported: int = Field(ge=1)
    n_unclear: int = Field(ge=0)  # excluded from the fit
    bacc_at_tau: float = Field(ge=0.0, le=1.0)
    bacc_at_tau_ci: tuple[float | None, float | None]
    bacc_at_0_5: float = Field(ge=0.0, le=1.0)
    bacc_at_0_5_ci: tuple[float | None, float | None]
    n_families: int = Field(ge=0)
    kappa_r1_r2: float | None = None
    n_overlap: int = Field(ge=0)
