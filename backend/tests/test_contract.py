"""The contract stays consistent: examples match the models, and generated files are current."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

import pytest
from fastapi.routing import APIRoute
from pydantic import TypeAdapter

from pricelab.api import (
    routes_analyses,
    routes_datasets,
    routes_explain,
    routes_health,
    routes_imports,
    routes_jobs,
    routes_scenarios,
)
from pricelab.api.examples import EXAMPLES_DIR, example_path
from pricelab.settings import REPO_ROOT

ROUTES: list[APIRoute] = [
    route
    for module in (
        routes_health,
        routes_datasets,
        routes_analyses,
        routes_scenarios,
        routes_jobs,
        routes_imports,
        routes_explain,
    )
    for route in module.router.routes
    if isinstance(route, APIRoute)
]
JSON_ROUTES = [r for r in ROUTES if r.response_model is not None]
BODY_ROUTES = [
    r
    for r in ROUTES
    if r.body_field is not None and example_path(r.operation_id, request=True).is_file()
]
# Operations whose success response has no JSON body.
NO_JSON_BODY = {"delete_dataset", "download_export"}


def _load(path: Any) -> Any:
    return json.loads(path.read_text("utf-8"))


def test_operation_ids_are_unique() -> None:
    ids = [route.operation_id for route in ROUTES]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("route", JSON_ROUTES, ids=lambda r: r.operation_id)
def test_every_json_operation_has_a_valid_example(route: APIRoute) -> None:
    path = example_path(route.operation_id)
    assert path.is_file(), f"missing example {path.name}"
    TypeAdapter(route.response_model).validate_python(_load(path))


@pytest.mark.parametrize("route", BODY_ROUTES, ids=lambda r: r.operation_id)
def test_request_examples_are_valid(route: APIRoute) -> None:
    assert route.body_field is not None
    annotation = route.body_field.field_info.annotation
    TypeAdapter(annotation).validate_python(_load(example_path(route.operation_id, request=True)))


def test_no_orphan_examples() -> None:
    known = {route.operation_id for route in ROUTES}
    for path in EXAMPLES_DIR.glob("*.json"):
        op_id = path.name.removesuffix(".json").removesuffix(".request")
        assert op_id in known, f"{path.name} matches no operation"


def test_every_operation_without_json_is_known() -> None:
    assert {r.operation_id for r in ROUTES if r.response_model is None} == NO_JSON_BODY


def test_generated_contract_files_are_current() -> None:
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "gen_contract.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
