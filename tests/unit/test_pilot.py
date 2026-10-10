from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import pytest

from crl_bench.pilot import (
    Candidate,
    SelectionError,
    percentile,
    render_report,
    run_pilot,
    select_letters,
    selection_payload,
)
from crl_bench.providers.base import ChatRequest, ChatResponse
from crl_bench.providers.config import ModelConfig
from crl_bench.references.resolve import Catalogs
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
    assert set(payload) == {"export", "seed", "n", "criteria", "counts", "letter_ids"}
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
                    {"reference": "21 CFR 999.1", "citation_ids": []},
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
    )


def _letters(n: int = 4) -> tuple[list[Candidate], dict[str, str]]:
    chosen = _cands()[:n]
    texts = {
        c.letter_id: (
            f"{LETTER_MARKER}\nDeficiency one of {c.letter_id}\nDeficiency two of {c.letter_id}\n"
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
    assert "invented" not in report
    assert "T1 extraction | 4 | 100.0% (4/4) | PASS" in report
    assert "deficiencies per letter (trial 0, letters with a valid T1): mean 3.00" in report
    assert "exact substring of the letter text: 66.7% (8/12)" in report  # 1 of 3 invented
    cfr_row = next(ln for ln in report.splitlines() if ln.startswith("| cfr |"))
    # 12 deficiencies: "211.68(a)" resolves with paragraph not checked, 999.1 is unresolved/invalid
    assert cfr_row.split("|")[3].strip() == "12"
    assert "max input tokens, T1: 100 against the limit 12288" in report
    assert "max input tokens, T2: 100 against the limit 15360" in report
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
    assert "context overflow" in report
    assert "excluded" in report
    assert SCHEMA_HEADING not in report
