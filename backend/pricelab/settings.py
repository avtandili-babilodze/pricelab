"""Paths and runtime settings, read once from the environment (and the local `.env` file).

Nothing secret is stored here: the Claude API key is read by the `explain` package directly from
the environment and never leaves the backend.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
"""The repository root (the folder that holds `backend/`, `frontend/` and `data/`)."""

load_dotenv(REPO_ROOT / ".env", override=False)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw else default


@dataclass(frozen=True)
class Settings:
    """Runtime settings. Override any of them with the environment variable in brackets."""

    data_dir: Path
    """Root for local data [PRICELAB_DATA_DIR]. Datasets and results live in `cache/` below it."""

    frontend_dist: Path
    """The built frontend served at `/` (`frontend/dist`)."""

    ai_model: str
    """Claude model used for explanations [PRICELAB_AI_MODEL]."""

    ai_session_cap_usd: float
    """Maximum spend on explanations per server session, in US dollars [PRICELAB_AI_CAP_USD]."""

    job_workers: int
    """How many background jobs may run at once [PRICELAB_JOB_WORKERS]."""

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def sample_dir(self) -> Path:
        return self.data_dir / "sample"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Build the settings once per process."""
    data_dir = Path(os.environ.get("PRICELAB_DATA_DIR", REPO_ROOT / "data"))
    return Settings(
        data_dir=data_dir,
        frontend_dist=REPO_ROOT / "frontend" / "dist",
        ai_model=os.environ.get("PRICELAB_AI_MODEL", "claude-opus-5-5"),
        ai_session_cap_usd=_env_float("PRICELAB_AI_CAP_USD", 1.0),
        job_workers=int(os.environ.get("PRICELAB_JOB_WORKERS", "2")),
    )
