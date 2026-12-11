"""Example responses from `contract/examples/`, one JSON file per API operation.

They serve three purposes: they document the API (docs/API.md links to them), the frontend
uses them as mocks, and until the real services are wired in the API routes return them.
`tests/test_contract.py` validates every file against its pydantic model.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

from pricelab.settings import REPO_ROOT

EXAMPLES_DIR = REPO_ROOT / "contract" / "examples"


def example_path(operation_id: str, *, request: bool = False) -> Path:
    suffix = ".request.json" if request else ".json"
    return EXAMPLES_DIR / f"{operation_id}{suffix}"


@cache
def _read(path: Path) -> str:
    return path.read_text("utf-8")


def example(operation_id: str) -> Any:
    """The example response body of an operation, as plain JSON data."""
    return json.loads(_read(example_path(operation_id)))
