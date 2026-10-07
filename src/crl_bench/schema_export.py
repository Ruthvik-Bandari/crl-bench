"""Generate the committed JSON schemas for LLM structured outputs."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from crl_bench.schemas import ClassificationMappingOutput, ExtractionOutput, RemediationOutput

EXPORTED: dict[str, type[BaseModel]] = {
    "extraction_output": ExtractionOutput,
    "classification_mapping_output": ClassificationMappingOutput,
    "remediation_output": RemediationOutput,
}


def render_schemas() -> dict[str, str]:
    """Map of file name -> schema text, exactly as it should appear on disk."""
    return {
        f"{name}.schema.json": json.dumps(model.model_json_schema(), indent=2, sort_keys=True)
        + "\n"
        for name, model in EXPORTED.items()
    }


def stale_schemas(directory: Path) -> list[str]:
    """File names under ``directory`` that are missing or differ from the models."""
    return [
        name
        for name, text in render_schemas().items()
        if not (directory / name).is_file() or (directory / name).read_text("utf-8") != text
    ]


def write_schemas(directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for name, text in render_schemas().items():
        path = directory / name
        path.write_text(text, "utf-8")
        written.append(path)
    return written
