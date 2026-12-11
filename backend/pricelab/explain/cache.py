"""Cache of finished explanations, in memory and on disk, so a repeat click costs nothing.

The key is a SHA-256 hash of everything that determines the answer:

    key = sha256( canonical_json({prompt_version, model, language, summary}) )

The summary is canonical JSON (sorted keys), so the same result always hashes to the same key,
and any change in the numbers, the language, the model or the system prompt gives a new key.
Entries are written to `<cache_dir>/<key>.json`, so they survive a server restart.

Nothing secret is stored: an entry holds the explanation text, the model, the token counts and
the cost. Disk problems never break an explanation: the cache is an optimisation, so a failed
read is a miss and a failed write is logged and ignored.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from pricelab.explain.prompt import PROMPT_VERSION, canonical_json
from pricelab.schema import ExplainPage, Language

log = logging.getLogger(__name__)


class CachedExplanation(BaseModel):
    """One finished explanation and what it cost when it was made."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    page: ExplainPage
    language: Language
    requested_model: str
    model: str
    """The model that wrote the text (a server-side fallback may differ from the request)."""
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    created_at: datetime


def cache_key(summary: dict[str, Any], language: Language, model: str) -> str:
    payload = {
        "prompt_version": PROMPT_VERSION,
        "model": model,
        "language": language,
        "summary": summary,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


class ExplanationCache:
    """Thread-safe two-level cache: a dict in memory, JSON files on disk (optional)."""

    def __init__(self, directory: Path | None) -> None:
        self._directory = directory
        self._memory: dict[str, CachedExplanation] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> CachedExplanation | None:
        with self._lock:
            hit = self._memory.get(key)
        if hit is not None:
            return hit
        hit = self._read(key)
        if hit is not None:
            with self._lock:
                self._memory[key] = hit
        return hit

    def put(self, key: str, entry: CachedExplanation) -> None:
        with self._lock:
            self._memory[key] = entry
        self._write(key, entry)

    def _path(self, key: str) -> Path | None:
        return None if self._directory is None else self._directory / f"{key}.json"

    def _read(self, key: str) -> CachedExplanation | None:
        path = self._path(key)
        if path is None or not path.is_file():
            return None
        try:
            return CachedExplanation.model_validate_json(path.read_text("utf-8"))
        except (OSError, ValidationError, ValueError):
            log.warning("Ignoring an unreadable explanation cache file: %s", path.name)
            return None

    def _write(self, key: str, entry: CachedExplanation) -> None:
        path = self._path(key)
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Write then rename, so a crash never leaves a half-written file under the real name.
            temporary = path.with_suffix(f".{threading.get_ident()}.tmp")
            temporary.write_text(entry.model_dump_json(indent=2), "utf-8")
            os.replace(temporary, path)
        except OSError:
            log.warning("Could not write the explanation cache file %s", path.name)
