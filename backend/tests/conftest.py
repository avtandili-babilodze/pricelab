"""Shared pytest fixtures."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pricelab.main import create_app


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app()) as test_client:
        yield test_client


@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    """An empty data directory (use instead of the real data/ folder)."""
    (tmp_path / "cache").mkdir()
    return tmp_path
