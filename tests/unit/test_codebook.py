"""The codebook quotes the unit rule, boilerplate, redactions and prompt rules verbatim.

Blocks are hand-copied (see the header comment in protocols/annotation.md); this test and
`crl-bench codebook check` are the guard against drift.
"""

import re
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from crl_bench.cli import app
from crl_bench.codebook import (
    ALL_BLOCKS,
    CODEBOOK,
    D015_BLOCKS,
    check_codebook,
    codebook_blocks,
    d015_bullets,
    norm,
    source_blocks,
)
from crl_bench.schemas import Category

ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()
D015_FILES = (
    "protocols/decisions.md",
    "prompts/t1_extraction.v2.md",
    "prompts/t2t3_classify_map_closed.v1.md",
)


def test_d015_item8_has_six_bullets() -> None:
    text = (ROOT / "protocols" / "decisions.md").read_text(encoding="utf-8")
    assert len(d015_bullets(text)) == len(D015_BLOCKS) == 6


@pytest.mark.parametrize("name", ALL_BLOCKS)
def test_block_equals_its_source(name: str) -> None:
    blocks = codebook_blocks((ROOT / CODEBOOK).read_text(encoding="utf-8"))
    assert norm(blocks[name]) == source_blocks(ROOT)[name]


def test_no_drift_and_no_unknown_blocks() -> None:
    assert check_codebook(ROOT) == []


def test_categories_equal_schema_enum() -> None:
    blocks = codebook_blocks((ROOT / CODEBOOK).read_text(encoding="utf-8"))
    values = re.findall(r"^- ([a-z_]+):", blocks["categories"], re.M)
    assert values == [c.value for c in Category]


def _scratch_copy(tmp_path: Path) -> Path:
    for rel in (str(CODEBOOK), *D015_FILES):
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, dest)
    return tmp_path


def test_cli_passes_on_clean_copy(tmp_path: Path) -> None:
    result = runner.invoke(app, ["codebook", "check", "--root", str(_scratch_copy(tmp_path))])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("name", ALL_BLOCKS)
def test_changing_a_block_word_fails_test_logic_and_cli(name: str, tmp_path: Path) -> None:
    root = _scratch_copy(tmp_path)
    path = root / CODEBOOK
    text = path.read_text(encoding="utf-8")
    pattern = rf"(<!-- BEGIN VERBATIM {name} -->\n> \S+ )(\S+)"
    mutated, n = re.subn(pattern, r"\1MUTATED", text, count=1)
    assert n == 1
    path.write_text(mutated, encoding="utf-8")
    errors = check_codebook(root)
    assert errors == [f"{name}: differs from its source"]
    result = runner.invoke(app, ["codebook", "check", "--root", str(root)])
    assert result.exit_code == 1
    assert name in result.output
