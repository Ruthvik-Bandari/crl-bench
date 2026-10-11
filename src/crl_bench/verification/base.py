"""The verifier protocol, a fake for tests, and the pinned config's loader."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

import yaml
from pydantic import ValidationError

from crl_bench.hashing import canonical_json, sha256_bytes, sha256_text
from crl_bench.schemas import VerifierConfig


class VerifierConfigError(ValueError):
    """``configs/verifier.yaml`` is unreadable or invalid."""


class Verifier(Protocol):
    """Scores how well a premise supports a claim, in [0, 1]. ``version`` is
    ``<hf id>@<revision>#<weights sha12>``; ``config_sha256`` covers the scoring settings."""

    name: str
    version: str
    config_sha256: str

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """One score per (premise, claim) pair, in order."""
        ...


class FakeVerifier:
    """A table-driven verifier for tests: no model, no torch. Records every call."""

    name = "fake"

    def __init__(
        self,
        table: Mapping[tuple[str, str], float],
        default: float = 0.0,
        version: str = "fake/verifier@" + "0" * 40 + "#" + "0" * 12,
    ) -> None:
        self.table = dict(table)
        self.default = default
        self.version = version
        self.config_sha256 = sha256_text("fake-verifier-config")
        self.calls: list[tuple[str, str]] = []

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        self.calls.extend(pairs)
        return [self.table.get(p, self.default) for p in pairs]


def verifier_config_sha256(cfg: VerifierConfig) -> str:
    """Hash of the scoring-relevant fields; batch, device and the threshold grid do not change
    a score, so they are left out."""
    return sha256_text(
        canonical_json(
            {
                "model": cfg.model,
                "revision": cfg.revision,
                "weights_sha256": cfg.weights_sha256,
                "input_format": cfg.input_format,
                "max_input_length": cfg.max_input_length,
                "chunk_words": cfg.chunk_words,
                "dtype": cfg.dtype,
            }
        )
    )


def verifier_version(cfg: VerifierConfig) -> str:
    return f"{cfg.model}@{cfg.revision}#{cfg.weights_sha256[:12]}"


def load_verifier_config(path: Path) -> tuple[VerifierConfig, str]:
    """The validated config and the sha256 of the file's bytes."""
    data = path.read_bytes()
    try:
        raw = yaml.safe_load(data)
        return VerifierConfig.model_validate(raw), sha256_bytes(data)
    except yaml.YAMLError as exc:
        raise VerifierConfigError(
            f"{path}: invalid YAML ({getattr(exc, 'problem', None) or 'syntax'})"
        ) from None
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc']))}: {e['msg']}"
            for e in exc.errors(include_input=False, include_url=False)
        )
        raise VerifierConfigError(f"{path}: {problems}") from None
