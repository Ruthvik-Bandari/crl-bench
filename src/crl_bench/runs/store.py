"""Run store: cache + ledger. Resume = ``get`` first; only genuinely new calls are ledgered."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from crl_bench.providers.config import ModelConfig
from crl_bench.runs.cache import ResponseCache
from crl_bench.runs.ledger import Ledger, LedgerEntry, make_entry
from crl_bench.schemas import RunKey, RunRecord


class RunStore:
    def __init__(self, root: Path = Path("runs")) -> None:
        self.cache = ResponseCache(root / "cache")
        self.ledger = Ledger(root / "ledger")

    def get(self, key: RunKey) -> RunRecord | None:
        return self.cache.get(key)

    def record_new(
        self,
        record: RunRecord,
        config: ModelConfig,
        entries: Sequence[LedgerEntry] | None = None,
    ) -> bool:
        """Cache a freshly made record and ledger it (``entries``, one per model call; default
        one primary entry for the whole record). Returns False (no ledger line) if the
        identical record was already cached; raises ``CacheError`` for a conflicting one."""
        if not self.cache.put(record):
            return False
        for entry in entries if entries is not None else [make_entry(record, config)]:
            self.ledger.append(entry)
        return True
