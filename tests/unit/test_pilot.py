from __future__ import annotations

import csv
import json
import re
from datetime import date
from pathlib import Path

import pytest

from crl_bench.pilot import (
    Candidate,
    SelectionError,
    gold_letters,
    paragraph_not_checked,
    percentile,
    reference_rows,
    render_report,
    run_pilot,
    select_letters,
    selection_payload,
)
from crl_bench.pilot_refs import (
    AUDIT_COLUMNS,
    AuditMergeError,
    RefRow,
    audit_name,
    write_reference_audit,
)
from crl_bench.providers.base import ChatRequest, ChatResponse
from crl_bench.providers.config import ModelConfig
from crl_bench.references.resolve import Catalogs, resolve_all
from crl_bench.runs.runner import SCHEMA_HEADING
from crl_bench.runs.store import RunStore
from crl_bench.schemas import SourceArchive

VERSION = "fake:1b@sha256:abc123abc123"
LETTER_MARKER = "ZZ-LETTER-TEXT-ZZ"
MODEL_MARKER = "ZZ-MODEL-SUMMARY-ZZ"


def _cands(per_family: int = 1) -> list[Candidate]:
    out: list[Candidate] = []
    for i in range(60):
        archive = SourceArchive.APPROVED if i % 2 == 0 else SourceArchive.UNAPPROVED
        source = "openfda" if i % 6 == 0 else "pdf"
        out.append(
            Candidate(
                f"crl-{i:03d}",
                archive,
                f"fam-{i // (per_family * 2)}",
                date(2020, 1, 1),
                source,
                None if source == "openfda" else 5,
                1000,
            )
        )
    return out


@pytest.mark.parametrize("seed", [1, 2, 3, 20261010])
def test_selection_constraints(seed: int) -> None:
    cands = _cands(per_family=2)
    chosen = select_letters(cands, 10, seed)
    assert len(chosen) == 10
    assert len({c.family_id for c in chosen}) == 10
    approved = [c for c in chosen if c.archive is SourceArchive.APPROVED]
    assert len(approved) == 5
    assert sum(c.text_source == "openfda" for c in approved) >= 2
    assert sum(c.text_source == "pdf" for c in approved) >= 2
    assert [c.letter_id for c in chosen] == sorted(c.letter_id for c in chosen)
    assert select_letters(cands, 10, seed) == chosen  # deterministic
    assert select_letters(list(reversed(cands)), 10, seed) == chosen  # input order irrelevant


def test_selection_varies_with_seed_and_fails_loudly() -> None:
    cands = _cands()
    assert select_letters(cands, 10, 1) != select_letters(cands, 10, 2)
    only_pdf = [c for c in cands if c.text_source == "pdf"]
    with pytest.raises(SelectionError, match="openfda"):
        select_letters(only_pdf, 10, 1)
    with pytest.raises(SelectionError, match="even"):
        select_letters(cands, 9, 1)


def test_selection_payload_has_no_text() -> None:
    chosen = select_letters(_cands(), 10, 7)
    payload = selection_payload(chosen, 10, 7, "2026-10-05")
    assert set(payload) == {"export", "seed", "n", "criteria", "counts", "letter_ids", "strata"}
    assert payload["letter_ids"] == [c.letter_id for c in chosen]


def test_percentile() -> None:
    assert percentile([], 50) == 0.0
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([1, 2, 3, 4], 95) == pytest.approx(3.85)


class FakePilotProvider:
    def __init__(self, input_tokens: int = 100) -> None:
        self.calls = 0
        self.input_tokens = input_tokens

    def resolve_model_version(self) -> str:
        return VERSION

    def complete(self, req: ChatRequest) -> ChatResponse:
        self.calls += 1
        payload: dict[str, object]
        if "<letter>" in req.user:
            body = req.user.split("<letter>")[1].split("</letter>")[0].strip()
            lines = [ln for ln in body.splitlines() if ln.startswith("Deficiency")]
            quotes = [*lines, "This quote was invented by the model."]
            payload = {
                "deficiencies": [
                    {"quote": q, "summary": MODEL_MARKER, "fda_requests": ["Provide data."]}
                    for q in quotes
                ],
                "abstain_reason": None,
            }
        else:
            payload = {
                "primary_category": "product_quality",
                "secondary_category": None,
                "confidence": 0.6,
                "references": [
                    {"reference": "21 CFR 211.68(a)", "citation_ids": []},
                    {"reference": "Guidance for Industry: Imaginary Widget Controls"},
                    {"reference": "ICH Q1A(R2): Rocket Surgery Basics"},
                ],
                "abstain_reason": None,
            }
        return ChatResponse(
            text=json.dumps(payload),
            input_tokens=self.input_tokens,
            output_tokens=50,
            model_version=VERSION,
            latency_s=1.5,
            finish_reason="stop",
        )


def _cfg() -> ModelConfig:
    return ModelConfig(
        name="fake",
        provider="openai_compatible",
        base_url="http://x.invalid/v1",
        model="fake:1b",
        params={"temperature": 0.7, "seed": 0},  # type: ignore[arg-type]
        supports_json_schema=True,
        context_window=16384,
        task_max_tokens={"T1": 4096, "T2": 1024},
    )


def _letters(n: int = 4) -> tuple[list[Candidate], dict[str, str]]:
    chosen = _cands()[:n]
    texts = {
        c.letter_id: (
            f"{LETTER_MARKER}\nDeficiency one of {c.letter_id} (see 21 CFR 211.68(a))\n"
            f"Deficiency two of {c.letter_id}\n"
        )
        for c in chosen
    }
    return chosen, texts


def test_pilot_report_is_text_free_deterministic_and_resumable(
    tmp_path: Path, real_catalogs: Catalogs
) -> None:
    chosen, texts = _letters()
    store = RunStore(tmp_path / "runs")
    p = FakePilotProvider()
    run = run_pilot(p, _cfg(), chosen, texts, store, 1, progress=None)
    first_calls = p.calls
    assert first_calls == 4 + 4 * 3  # 4 T1 + 3 deficiencies per letter
    report = render_report(run, real_catalogs, "2026-10-05", 5)
    assert LETTER_MARKER not in report
    assert MODEL_MARKER not in report
    assert "invented by the model" not in report
    assert "T1 extraction | 4 | 100.0% (4/4) | PASS" in report
    assert "deficiencies per letter (trial 0, letters with a valid T1): mean 3.00" in report
    assert "verbatim (tiers 1, 2, 2h): 66.7% (8/12)" in report  # 1 of 3 invented
    cfr_row = next(ln for ln in report.splitlines() if ln.startswith("| cfr |"))
    # 12 deficiencies: "211.68(a)" resolves with paragraph not checked, 999.1 is unresolved/invalid
    assert cfr_row.split("|")[3].strip() == "12"
    ref_rows = {
        ln.split("|")[1].strip(): [c.strip() for c in ln.split("|")[2:-1]]
        for ln in report.splitlines()
        if ln.startswith(("| cfr |", "| ich |", "| fda_guidance |"))
    }
    # columns: resolved, paragraph not checked, ambiguous, unresolved, unverifiable, invalid, rows
    assert ref_rows["fda_guidance"][4] == "12"  # a closed-book title is unverifiable
    assert ref_rows["fda_guidance"][3] == "0"
    assert "copied_from_input: 4" in report  # the CFR cite appears in 4 of the 12 given texts
    assert "code_title_mismatch: 12" in report
    assert "post_dated: not checkable" in report
    assert "max input tokens, T1: 100 against the limit 12288" in report
    assert "max input tokens, T2+T3: 100 against the limit 15360" in report
    assert VERSION in report
    assert not re.search(r"\d{4}-\d{2}-\d{2}T|\d{2}:\d{2}:\d{2}", report)  # no timestamps

    p2 = FakePilotProvider()
    again = run_pilot(p2, _cfg(), chosen, texts, store, 1, progress=None)
    assert p2.calls == 0
    assert again.t1_summary.new == 0
    assert render_report(again, real_catalogs, "2026-10-05", 5) == report


def test_pilot_context_overflow_letter_is_excluded_and_reported(
    tmp_path: Path, real_catalogs: Catalogs
) -> None:
    chosen, texts = _letters(2)
    run = run_pilot(
        FakePilotProvider(input_tokens=12288), _cfg(), chosen, texts, RunStore(tmp_path), 1, None
    )
    assert set(run.excluded) == {c.letter_id for c in chosen}
    report = render_report(run, real_catalogs, "2026-10-05", 5)
    assert "`resolved` means only that the identifier exists on the letter date" in report
    assert "context overflow" in report
    assert "excluded" in report
    assert SCHEMA_HEADING not in report


def test_reference_audit_csv_is_blank_and_keeps_human_labels(
    tmp_path: Path, real_catalogs: Catalogs
) -> None:
    chosen, texts = _letters(1)
    run = run_pilot(FakePilotProvider(), _cfg(), chosen, texts, RunStore(tmp_path / "r"), 1, None)
    rows, n = reference_rows(run, real_catalogs, {})
    assert n == 9  # 3 deficiencies x 3 references
    path = tmp_path / "audit.csv"
    write_reference_audit(path, rows)
    with path.open(newline="") as fh:
        got = list(csv.DictReader(fh))
    assert tuple(got[0]) == AUDIT_COLUMNS
    assert all(r["audit_class"] == "" for r in got)
    assert "reason" in AUDIT_COLUMNS
    assert all(r["reason"] for r in got)  # the resolver's reason is exported
    assert {r["kind"] for r in got} == {"cfr", "ich", "fda_guidance"}
    got[0]["audit_class"] = "invented"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=AUDIT_COLUMNS)
        w.writeheader()
        w.writerows(got)
    write_reference_audit(path, rows)  # a re-run keeps the human's label
    with path.open(newline="") as fh:
        again = list(csv.DictReader(fh))
    assert again[0]["audit_class"] == "invented"
    assert sum(bool(r["audit_class"]) for r in again) == 1


def test_audit_path_includes_the_model_alias() -> None:
    legacy = "ollama-crl-qwen2.5-14b-16k"
    assert audit_name(legacy, "v2", t1_default=True) == "pilot-reference-audit.csv"
    assert audit_name(legacy, "v1", t1_default=False) == "pilot-reference-audit-v1.csv"
    other = audit_name("vllm-x", "v2", t1_default=True)
    assert other == "pilot-reference-audit-vllm-x.csv"
    assert audit_name("vllm-x", "v1", t1_default=False) == "pilot-reference-audit-vllm-x-v1.csv"


def _ref(raw: str, status: str = "resolved", reason: str = "r") -> RefRow:
    return RefRow("crl-a", "crl-a#d1", raw, "cfr", status, reason, (), False)


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def _label(path: Path, labels: list[str]) -> None:
    got = _read(path)
    for row, lab in zip(got, labels, strict=True):
        row["audit_class"] = lab
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=AUDIT_COLUMNS)
        w.writeheader()
        w.writerows(got)


def test_audit_merge_key_is_unique_per_occurrence(tmp_path: Path) -> None:
    path = tmp_path / "a.csv"
    rows = [_ref("21 CFR 211"), _ref("21 CFR 211"), _ref("21 CFR 314.50")]
    write_reference_audit(path, rows)
    _label(path, ["correct", "", "invented"])
    write_reference_audit(path, rows)
    # one human label is never copied onto its twin row
    assert [r["audit_class"] for r in _read(path)] == ["correct", "", "invented"]


def test_audit_labels_follow_the_citation_not_the_status_order(tmp_path: Path) -> None:
    raw = "ICH E2B(R3) and ICH Q9"

    def row(cit: str, status: str, reason: str) -> RefRow:
        return RefRow("crl-a", "crl-a#d1", raw, "ich", status, reason, (), False, cit)

    path = tmp_path / "a.csv"
    q9 = row("ICH Q9", "resolved", "single revision in catalog")
    write_reference_audit(path, [row("ICH E2B(R3)", "unresolved", "catalog entry unverified"), q9])
    got = _read(path)
    assert {r["citation"] for r in got} == {"ICH E2B(R3)", "ICH Q9"}
    _label(path, ["invented" if r["citation"] == "ICH E2B(R3)" else "correct" for r in got])
    write_reference_audit(path, [row("ICH E2B(R3)", "resolved", "exact code in ICH catalog"), q9])
    assert {r["citation"]: r["audit_class"] for r in _read(path)} == {
        "ICH E2B(R3)": "invented",
        "ICH Q9": "correct",
    }


def test_audit_merge_refuses_a_changed_labelled_group(tmp_path: Path) -> None:
    path = tmp_path / "a.csv"
    write_reference_audit(path, [_ref("21 CFR 211")])
    _label(path, ["correct"])
    before = path.read_text()
    with pytest.raises(AuditMergeError, match="1 row"):
        write_reference_audit(path, [_ref("21 CFR 211"), _ref("21 CFR 211", "verified_invalid")])
    with pytest.raises(AuditMergeError):
        write_reference_audit(path, [_ref("21 CFR 314.50")])  # the labelled row vanished
    assert path.read_text() == before
    # an unlabelled group may change freely
    path2 = tmp_path / "b.csv"
    write_reference_audit(path2, [_ref("21 CFR 211")])
    write_reference_audit(path2, [_ref("21 CFR 211"), _ref("21 CFR 211", "x")])
    assert len(_read(path2)) == 2


def test_gold_letters_are_stratified_and_seeded() -> None:
    strata = {f"crl-a{i}": "approved/pdf" for i in range(6)}
    strata |= {"crl-nda210605-20180517": "approved/openfda", "crl-nda1-1": "approved/openfda"}
    strata |= {f"crl-u{i}": "unapproved/pdf" for i in range(5)}
    got = gold_letters(strata, 5)
    assert len(got) == 3
    assert "crl-nda210605-20180517" in got
    assert "crl-nda1-1" in got
    assert sum(strata[i].startswith("unapproved") for i in got) == 1
    assert gold_letters(strata, 5) == got


def test_pilot_sends_per_task_max_tokens_and_keys_record_them(tmp_path: Path) -> None:
    chosen, texts = _letters(1)
    cfg = _cfg()
    store = RunStore(tmp_path / "r")
    seen: list[int] = []

    class Spy(FakePilotProvider):
        def complete(self, req: ChatRequest) -> ChatResponse:
            seen.append(req.params["max_tokens"])
            return super().complete(req)

    run = run_pilot(Spy(), cfg, chosen, texts, store, 1, None)
    assert seen[0] == 4096
    assert set(seen[1:]) == {1024}
    assert {r.key.params["max_tokens"] for r in run.t1_records.values()} == {4096}
    assert {r.key.params["max_tokens"] for r in run.t23_records.values()} == {1024}


def test_clamped_paragraph_cite_still_counts_as_paragraph_not_checked(
    real_catalogs: Catalogs,
) -> None:
    """A pre-history letter date appends to the reason; the column must not lose the row."""
    (old,) = resolve_all("21 CFR 314.50(d)(1)", date(2005, 1, 1), real_catalogs)
    assert "earliest available" in old.reason
    assert paragraph_not_checked(old.status.value, old.reason)
    (new,) = resolve_all("21 CFR 314.50(d)(1)", date(2024, 1, 1), real_catalogs)
    assert paragraph_not_checked(new.status.value, new.reason)
    (plain,) = resolve_all("21 CFR 314.50", date(2005, 1, 1), real_catalogs)
    assert not paragraph_not_checked(plain.status.value, plain.reason)
