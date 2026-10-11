"""The verifier protocol, a fake for tests, and the pinned config's loader."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import yaml
from pydantic import ValidationError

from crl_bench.hashing import canonical_json, sha256_bytes, sha256_text
from crl_bench.schemas import VerifierConfig
from crl_bench.verification import chunking
from crl_bench.verification.chunking import minicheck_chunks


class VerifierConfigError(ValueError):
    """``configs/verifier.yaml`` is unreadable or invalid."""


@dataclass(frozen=True)
class PairScore:
    """One support score in [0, 1]; ``truncated`` when the verifier had to cut its input."""

    score: float
    truncated: bool = False
    n_chunks: int = 1  # chunks the premise was scored in (the score is their max)


class Verifier(Protocol):
    """Scores how well a premise supports a claim, in [0, 1]. ``version`` is
    ``<hf id>@<revision>#<weights sha12>``; ``config_sha256`` covers the scoring settings."""

    name: str
    version: str
    config_sha256: str
    chunk_words: int  # MiniCheck's chunk size; part of config_sha256, so of every cache key

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[PairScore]:
        """One score per (premise, claim) pair, in order. The verifier chunks a long premise
        itself and returns the max over chunks."""
        ...


class FakeVerifier:
    """A table-driven verifier for tests: no model, no torch. Records every call."""

    name = "fake"

    def __init__(
        self,
        table: Mapping[tuple[str, str], float],
        default: float = 0.0,
        version: str = "fake/verifier@" + "0" * 40 + "#" + "0" * 12,
        *,
        chunk_words: int = 500,
        truncated: Collection[tuple[str, str]] = (),
    ) -> None:
        self.table = dict(table)
        self.default = default
        self.version = version
        self.chunk_words = chunk_words
        self.truncated = set(truncated)
        self.config_sha256 = sha256_text(f"fake-verifier-config:{chunk_words}")
        self.calls: list[tuple[str, str]] = []

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[PairScore]:
        self.calls.extend(pairs)
        out = []
        for premise, claim in pairs:
            chunks = minicheck_chunks(premise, self.chunk_words)
            best = max(self.table.get((c, claim), self.default) for c in chunks)
            if (premise, claim) in self.table:  # a whole-premise entry wins over per-chunk ones
                best = self.table[(premise, claim)]
            out.append(PairScore(best, (premise, claim) in self.truncated, len(chunks)))
        return out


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
                "sentence_splitter": chunking.SENTENCE_SPLITTER_VERSION,
            }
        )
    )


def verifier_version(cfg: VerifierConfig) -> str:
    return (
        f"{cfg.model}@{cfg.revision}#{cfg.weights_sha256[:12]}+{chunking.SENTENCE_SPLITTER_VERSION}"
    )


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
