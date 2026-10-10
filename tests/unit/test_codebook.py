"""The codebook quotes the unit rule, boilerplate, redactions and category glosses verbatim."""

import re
from pathlib import Path

from crl_bench.schemas import Category

ROOT = Path(__file__).resolve().parents[2]
CODEBOOK = (ROOT / "protocols" / "annotation.md").read_text(encoding="utf-8")
DECISIONS = (ROOT / "protocols" / "decisions.md").read_text(encoding="utf-8")
T1 = (ROOT / "prompts" / "t1_extraction.v2.md").read_text(encoding="utf-8")
T23 = (ROOT / "prompts" / "t2t3_classify_map_closed.v1.md").read_text(encoding="utf-8")


def norm(text: str) -> str:
    return " ".join(text.split())


def d015_item8_bullets() -> list[str]:
    start = DECISIONS.index("8. **Deficiency unit rule")
    end = DECISIONS.index("Pilot scoring:", start)
    body = DECISIONS[start:end]
    body = body[body.index("\n") :]  # drop the item heading's first line
    after_heading = body[body.index("\n   - ") :]  # first bullet
    parts = re.split(r"\n   - ", after_heading)
    return [norm(p) for p in parts if p.strip()]


def codebook_block(name: str) -> str:
    m = re.search(rf"<!-- BEGIN VERBATIM {name} -->\n(.*?)\n<!-- END VERBATIM -->", CODEBOOK, re.S)
    assert m, f"block {name} missing from annotation.md"
    return norm(
        "\n".join(line.removeprefix("> ").removeprefix(">") for line in m.group(1).split("\n"))
    )


def prompt_section(text: str, start_marker: str, end_marker: str) -> str:
    i = text.index(start_marker)
    return norm(text[i : text.index(end_marker, i)])


def test_d015_bullets_found() -> None:
    assert len(d015_item8_bullets()) == 6


def test_unit_rule_cross_ref_boilerplate_quote_headers_match_d015() -> None:
    bullets = d015_item8_bullets()
    names = ["unit_rule", "cross_ref", "boilerplate", "quote_redaction", "page_headers"]
    for name, bullet in zip(names, bullets[:5], strict=True):
        assert codebook_block(name) == bullet, name


def test_t1_prompt_redaction_rule_matches() -> None:
    expected = prompt_section(T1, "Redactions:", "\n\nIf the letter contains")
    assert codebook_block("t1_redactions") == expected


def test_t1_prompt_unit_sentence_is_in_unit_rule_context() -> None:
    # The prompt's boilerplate list is in the same words as D-015's list (items only).
    for phrase in ("letterhead", "addresses", "signature blocks", "resubmission-timeline"):
        assert phrase in codebook_block("boilerplate")
        assert phrase in norm(T1)


def test_category_glosses_and_tiebreak_match_prompt() -> None:
    glosses = prompt_section(T23, "- clinical_efficacy:", "\n\nTie-break:")
    assert codebook_block("categories") == glosses
    tie = prompt_section(T23, "Tie-break:", "\n\nTask:")
    assert codebook_block("tiebreak") == tie


def test_categories_equal_schema_enum() -> None:
    values = re.findall(r"^- ([a-z_]+):", codebook_block_raw("categories"), re.M)
    assert values == [c.value for c in Category]


def codebook_block_raw(name: str) -> str:
    m = re.search(rf"<!-- BEGIN VERBATIM {name} -->\n(.*?)\n<!-- END VERBATIM -->", CODEBOOK, re.S)
    assert m
    return "\n".join(line.removeprefix("> ").removeprefix(">") for line in m.group(1).split("\n"))
