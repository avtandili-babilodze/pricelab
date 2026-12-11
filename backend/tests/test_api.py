"""HTTP-level behaviour of the app shell (health, errors, mock routes)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from pricelab.schema import Health, JobStatus


def test_health(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert Health.model_validate(response.json()).status == "ok"


def test_unknown_api_route_is_json_404(client: TestClient) -> None:
    response = client.get("/api/no-such-thing")
    assert response.status_code == 404
    assert "detail" in response.json()


def test_invalid_body_gives_error_response(client: TestClient) -> None:
    response = client.post("/api/datasets/simulate", json={"n_days": 5})
    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "invalid_input"
    assert "n_days" in body["detail"]


def test_simulate_returns_a_job(client: TestClient) -> None:
    response = client.post("/api/datasets/simulate", json={})
    assert response.status_code == 202
    assert JobStatus.model_validate(response.json()).kind == "simulate"


def test_export_is_an_xlsx_file(client: TestClient) -> None:
    response = client.get("/api/datasets/any/export.xlsx")
    assert response.status_code == 200
    assert response.content[:2] == b"PK"  # xlsx files are zip archives
