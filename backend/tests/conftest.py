"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from pricelab.settings import Settings


@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    """An empty data directory (use instead of the real data/ folder)."""
    (tmp_path / "cache").mkdir()
    return tmp_path


@pytest.fixture
def settings(tmp_data_dir: Path) -> Settings:
    """Settings that keep everything inside a temporary folder and serve no frontend."""
    return Settings(
        data_dir=tmp_data_dir,
        frontend_dist=tmp_data_dir / "no-frontend",
        ai_model="claude-opus-5-5",
        ai_session_cap_usd=1.0,
        job_workers=2,
    )
