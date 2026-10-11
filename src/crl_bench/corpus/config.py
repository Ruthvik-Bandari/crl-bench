"""Load and validate ``configs/retrieval.yaml``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from crl_bench.hashing import sha256_bytes
from crl_bench.schemas import RetrievalConfig


class RetrievalConfigError(ValueError):
    """The retrieval config is unreadable or invalid."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """``safe_load`` that rejects duplicate mapping keys instead of keeping the last."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: set[Any] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"duplicate key {key!r}", key_node.start_mark
                )
            seen.add(key)
        return super().construct_mapping(node, deep)


def load_retrieval_config(path: Path) -> tuple[RetrievalConfig, str]:
    """Return the validated config and the sha256 of the file's bytes.

    Errors never carry the offending value (``from None`` drops the pydantic cause, whose
    traceback would print it).
    """
    data = path.read_bytes()
    try:
        raw = yaml.load(data, Loader=_UniqueKeyLoader)  # noqa: S506 - SafeLoader subclass
    except yaml.YAMLError as exc:
        detail = getattr(exc, "problem", None) or "invalid YAML"
        raise RetrievalConfigError(f"{path}: {detail}") from None
    if not isinstance(raw, dict):
        raise RetrievalConfigError(f"{path}: expected a mapping of sections")
    try:
        return RetrievalConfig.model_validate(raw), sha256_bytes(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc']))}: {e['msg']}"
            for e in exc.errors(include_input=False, include_url=False)
        )
        raise RetrievalConfigError(f"{path}: {problems}") from None
