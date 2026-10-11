"""Load and validate ``configs/retrieval.yaml``."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from crl_bench.hashing import sha256_bytes
from crl_bench.schemas import RetrievalConfig


class RetrievalConfigError(ValueError):
    """The retrieval config is unreadable or invalid."""


def load_retrieval_config(path: Path) -> tuple[RetrievalConfig, str]:
    """Return the validated config and the sha256 of the file's bytes."""
    data = path.read_bytes()
    try:
        raw = yaml.safe_load(data)
    except yaml.YAMLError as exc:
        raise RetrievalConfigError(f"{path}: invalid YAML") from exc
    if not isinstance(raw, dict):
        raise RetrievalConfigError(f"{path}: expected a mapping of sections")
    try:
        return RetrievalConfig.model_validate(raw), sha256_bytes(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc']))}: {e['msg']}"
            for e in exc.errors(include_input=False, include_url=False)
        )
        raise RetrievalConfigError(f"{path}: {problems}") from exc
