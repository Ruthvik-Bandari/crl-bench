"""Append-only cost ledger, one file per writer: one line per new, non-cached call.

Prompts and responses are never stored here, only identifiers, token counts, latency and cost.
"""

from __future__ import annotations

import os
import re
import socket
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from crl_bench.hashing import cache_key
from crl_bench.providers.config import ModelConfig
from crl_bench.schemas import RunKey, RunRecord

DEFAULT_LEDGER_DIR = Path("runs/ledger")


class LedgerError(Exception):
    """A ledger file contains an invalid line."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class LedgerEntry(_Frozen):
    cache_key: str
    call_kind: Literal["primary", "repair"] = "primary"
    attempt_id: str = ""  # one execute_item invocation; separates retries of the same key
    model: str
    task: str
    input_tokens: int
    output_tokens: int
    tokens_missing: bool
    latency_s: float
    cost_usd: float
    recorded_at: datetime


class Totals(_Frozen):
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0


class LedgerSummary(_Frozen):
    by_model: dict[str, Totals]
    by_task: dict[str, Totals]
    total: Totals


def compute_cost(config: ModelConfig, input_tokens: int, output_tokens: int) -> float:
    """USD cost; a ``None`` price (local model) counts as 0.0."""
    price_in = config.price_in_per_mtok or 0.0
    price_out = config.price_out_per_mtok or 0.0
    return input_tokens / 1e6 * price_in + output_tokens / 1e6 * price_out


def make_call_entry(
    key: RunKey,
    config: ModelConfig,
    *,
    call_kind: Literal["primary", "repair"],
    attempt_id: str,
    input_tokens: int | None,
    output_tokens: int | None,
    latency_s: float,
) -> LedgerEntry:
    in_tok = input_tokens or 0
    out_tok = output_tokens or 0
    return LedgerEntry(
        cache_key=cache_key(key),
        call_kind=call_kind,
        attempt_id=attempt_id,
        model=key.model,
        task=key.task.value,
        input_tokens=in_tok,
        output_tokens=out_tok,
        tokens_missing=input_tokens is None or output_tokens is None,
        latency_s=latency_s,
        cost_usd=compute_cost(config, in_tok, out_tok),
        recorded_at=datetime.now(UTC),
    )


def make_entry(
    record: RunRecord,
    config: ModelConfig,
    *,
    call_kind: Literal["primary", "repair"] = "primary",
    attempt_id: str = "",
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    latency_s: float | None = None,
) -> LedgerEntry:
    """Entry describing a whole record (one primary call) unless per-call figures are given."""
    return make_call_entry(
        record.key,
        config,
        call_kind=call_kind,
        attempt_id=attempt_id,
        input_tokens=record.input_tokens if input_tokens is None else input_tokens,
        output_tokens=record.output_tokens if output_tokens is None else output_tokens,
        latency_s=(
            max((record.finished_at - record.started_at).total_seconds(), 0.0)
            if latency_s is None
            else latency_s
        ),
    )


class Ledger:
    """One file per writer (``ledger-<host>-<pid>.jsonl``) so concurrent processes never
    interleave; readers merge all files."""

    def __init__(self, directory: Path = DEFAULT_LEDGER_DIR) -> None:
        self.directory = directory

    @property
    def writer_path(self) -> Path:
        host = re.sub(r"[^A-Za-z0-9.-]", "_", socket.gethostname())
        return self.directory / f"ledger-{host}-{os.getpid()}.jsonl"

    def append(self, entry: LedgerEntry) -> None:
        """Atomic append: O_APPEND, a single write of one line, then fsync."""
        self.directory.mkdir(parents=True, exist_ok=True)
        line = (entry.model_dump_json() + "\n").encode("utf-8")
        fd = os.open(self.writer_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line)
            os.fsync(fd)
        finally:
            os.close(fd)

    def entries(self) -> list[LedgerEntry]:
        """All entries, deduped on (cache_key, call_kind, attempt_id): files sorted by name, then
        line order. Duplicates must be identical except ``recorded_at``, else ``LedgerError``."""
        out: dict[tuple[str, str, str], LedgerEntry] = {}
        for path in sorted(self.directory.glob("ledger-*.jsonl")):
            with path.open(encoding="utf-8") as fh:
                for n, line in enumerate(fh, 1):
                    if not line.strip():
                        continue
                    try:
                        e = LedgerEntry.model_validate_json(line)
                    except ValidationError as exc:
                        raise LedgerError(f"{path}:{n}: invalid ledger line") from exc
                    ident = (e.cache_key, e.call_kind, e.attempt_id)
                    first = out.setdefault(ident, e)
                    if first is not e and _essence(first) != _essence(e):
                        raise LedgerError(
                            f"{path}:{n}: conflicting duplicate ledger entry for "
                            f"{e.cache_key} ({e.call_kind}, attempt {e.attempt_id!r})"
                        )
        return list(out.values())


def _essence(e: LedgerEntry) -> dict[str, object]:
    return e.model_dump(mode="json", exclude={"recorded_at"})


def _add(totals: dict[str, Totals], name: str, e: LedgerEntry) -> None:
    t = totals[name]
    totals[name] = Totals(
        calls=t.calls + 1,
        input_tokens=t.input_tokens + e.input_tokens,
        output_tokens=t.output_tokens + e.output_tokens,
        cost_usd=t.cost_usd + e.cost_usd,
        latency_s=t.latency_s + e.latency_s,
    )


def summarize_ledger(directory: Path = DEFAULT_LEDGER_DIR) -> LedgerSummary:
    by_model: dict[str, Totals] = defaultdict(Totals)
    by_task: dict[str, Totals] = defaultdict(Totals)
    total: dict[str, Totals] = defaultdict(Totals)
    for e in Ledger(directory).entries():
        _add(by_model, e.model, e)
        _add(by_task, e.task, e)
        _add(total, "all", e)
    return LedgerSummary(by_model=dict(by_model), by_task=dict(by_task), total=total["all"])
