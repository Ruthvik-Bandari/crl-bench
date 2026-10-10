"""Content-addressed response cache. A cached record is never overwritten.

Layout: ``root/<k[:2]>/<k>.json`` with ``k = cache_key(record.key)``. ``trial_id`` is part of
the key, so repeated samples of one item occupy distinct files.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from crl_bench.hashing import cache_key
from crl_bench.io import atomic_write_text
from crl_bench.schemas import RunKey, RunRecord

DEFAULT_CACHE_ROOT = Path("runs/cache")


class CacheError(Exception):
    """A cache entry is corrupt, tampered with, or would be overwritten by a different record."""


class ResponseCache:
    def __init__(self, root: Path = DEFAULT_CACHE_ROOT) -> None:
        self.root = root

    def path_for(self, key: RunKey) -> Path:
        k = cache_key(key)
        return self.root / k[:2] / f"{k}.json"

    def get(self, key: RunKey) -> RunRecord | None:
        """Return the validated record, ``None`` if absent. Never returns or deletes a bad one."""
        path = self.path_for(key)
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except (OSError, UnicodeDecodeError) as exc:
            raise CacheError(f"{path}: unreadable: {exc}") from exc
        try:
            record = RunRecord.model_validate_json(text)
        except ValidationError as exc:
            raise CacheError(f"{path}: corrupt cache record ({exc.error_count()} errors)") from exc
        if record.cache_key != cache_key(record.key) or record.cache_key != cache_key(key):
            raise CacheError(f"{path}: cache_key does not match the record's key (tampered?)")
        return record

    def put(self, record: RunRecord) -> bool:
        """Store ``record``. Returns True if newly written, False for an identical no-op.

        Raises ``CacheError`` if a different record already exists for this key.
        """
        if record.cache_key != cache_key(record.key):
            raise CacheError("record.cache_key does not match cache_key(record.key)")
        path = self.path_for(record.key)
        payload = record.model_dump_json()
        try:
            existing = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            atomic_write_text(path, payload)
            return True
        except (OSError, UnicodeDecodeError) as exc:
            raise CacheError(f"{path}: unreadable: {exc}") from exc
        if existing == payload:
            return False
        raise CacheError(f"{path}: refusing to overwrite a different cached record")
