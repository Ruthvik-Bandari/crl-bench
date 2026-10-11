"""Record and replay model responses, for the golden-file regression (CI gate 4).

``RecordedProvider`` answers a request from ``responses.jsonl`` by the sha256 of the request (the
system prompt, the user message, the JSON schema and the sampling params, which include the
per-trial seed). A request nobody recorded raises ``RecordedMissError``: the prompt or an input
changed, so the fixture must be re-recorded. It never calls a model and needs no network.

``RecordingProvider`` wraps a real (local) provider and appends what it returns. It never rewrites
the file (``responses.jsonl`` is append-only; an existing non-empty file is refused with
``RecordingExistsError``). The recording command lives with the golden fixture it records, in
``tests/golden_record.py`` (``CRL_BENCH_LIVE=1 uv run python -m tests.golden_record --model
<local alias>``): this module imports nothing from ``tests``.

A line is ``{"request_sha256": ..., "response": {...}}`` and, for the one hand-written invalid
first answer, ``"synthetic": true`` (its repair response is a real recording).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Final

from crl_bench.hashing import canonical_json, sha256_bytes, sha256_text
from crl_bench.providers.base import ChatRequest, ChatResponse, Provider

SYNTHETIC_INVALID: Final = '{"primary_category": "not_a_category"}'


class RecordingExistsError(RuntimeError):
    """``responses.jsonl`` already has recordings: it is append-only, record once."""


class RecordedMissError(RuntimeError):
    """No recorded response for a request (deliberately not a ProviderError: it must stop the
    run, not become an ``error`` record)."""


def request_sha256(req: ChatRequest) -> str:
    return sha256_text(
        canonical_json(
            {
                "system": req.system,
                "user": req.user,
                "json_schema": req.json_schema,
                "params": req.params,
            }
        )
    )


def _load(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text("utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out.setdefault(row["request_sha256"], row)
    return out


class RecordedProvider:
    """Replays ``responses.jsonl``. Its model version is ``recorded@sha256:<sha of the file>``."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._rows = _load(path)
        self.version = f"recorded@sha256:{sha256_bytes(path.read_bytes())}"
        self.calls = 0

    def resolve_model_version(self) -> str:
        return self.version

    def complete(self, req: ChatRequest) -> ChatResponse:
        sha = request_sha256(req)
        row = self._rows.get(sha)
        if row is None:
            raise RecordedMissError(
                f"no recorded response for {sha}; the prompt or input changed: re-record"
            )
        self.calls += 1
        return ChatResponse.model_validate(row["response"])


class RecordingProvider:
    """Wraps ``inner`` and appends every new response to ``path``; a repeated request is answered
    from what is already recorded. ``invalid_at`` (1-based, counting T2+T3 requests) makes that
    one call return a hand-written invalid answer, marked synthetic, instead of calling ``inner``;
    the repair that follows goes to the real model."""

    def __init__(self, inner: Provider, path: Path, *, invalid_at: int | None = None) -> None:
        if path.exists() and path.stat().st_size:
            raise RecordingExistsError(
                f"{path} already has recordings; it is append-only: record once"
            )
        self._inner = inner
        self._path = path
        self._rows: dict[str, dict[str, Any]] = {}
        self._invalid_at = invalid_at
        self._t2_seen = 0

    def resolve_model_version(self) -> str:
        return self._inner.resolve_model_version()

    def __enter__(self) -> RecordingProvider:
        return self

    def __exit__(self, *exc: object) -> None:
        pass

    def _append(self, row: dict[str, Any]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self._rows[row["request_sha256"]] = row

    def complete(self, req: ChatRequest) -> ChatResponse:
        sha = request_sha256(req)
        if sha in self._rows:
            return ChatResponse.model_validate(self._rows[sha]["response"])
        is_t2 = "deficiencies" not in (req.json_schema or {}).get("properties", {})
        self._t2_seen += is_t2
        if is_t2 and self._t2_seen == self._invalid_at:
            resp = ChatResponse(
                text=SYNTHETIC_INVALID,
                input_tokens=max(1, len(req.system + req.user) // 4),  # plausible, or the runner
                output_tokens=12,  # flags the answer as a truncated prompt
                model_version=self._inner.resolve_model_version(), latency_s=0.0,
                finish_reason="stop",
            )  # fmt: skip
            self._append({"request_sha256": sha, "response": resp.model_dump(), "synthetic": True})
            return resp
        resp = self._inner.complete(req)
        self._append({"request_sha256": sha, "response": resp.model_dump()})
        return resp
