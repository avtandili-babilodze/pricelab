"""The HTTP API wiring: routes -> AppServices -> store and jobs, with fake service packages.

The statistics are replaced by fakes that return the contract examples, so these tests check the
plumbing (job flow, stored results, error codes, uploads, downloads) in isolation. End-to-end
tests with the real models live in test_e2e.py.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from pricelab import export, ingest, montecarlo, optimize, overview, sim
from pricelab.errors import AnalysisNotReady, NotFound
from pricelab.main import create_app
from pricelab.models import accuracy, forward, reverse
from pricelab.models.forward import DriversFit
from pricelab.schema import (
    AccuracyResult,
    BestPriceResult,
    BestPriceTable,
    CompetitorForecastResult,
    Dataset,
    DatasetOverview,
    DatasetSummary,
    DriversResult,
    ExplainEstimate,
    ExplainResponse,
    ExplainSettings,
    ExplainStatus,
    ExportManifest,
    ExportSheet,
    ImportFilePreview,
    JobStatus,
    ProductInfo,
    ProductSeries,
    SampleInfo,
    SimulationTruth,
    TableInfo,
    ValidationReport,
    ValidationResult,
    WhatIfResult,
)
from pricelab.services import AppServices
from pricelab.settings import Settings
from tests.helpers import example_json, tiny_dataset


def _example(model: Any, operation_id: str, **update: Any) -> Any:
    return model.model_validate(example_json(operation_id)).model_copy(update=update)


def returning_list(model: Any, operation_id: str) -> Any:
    """A fake that ignores its arguments and returns the example list."""
    return lambda *args, **kwargs: [model.model_validate(x) for x in example_json(operation_id)]


def for_dataset(model: Any, operation_id: str) -> Any:
    """A fake analysis: the example result, stamped with the dataset's id."""
    return lambda ds, *args, **kwargs: _example(model, operation_id, dataset_id=ds.id)


class FakeExplainer:
    def status(self) -> ExplainStatus:
        return _example(ExplainStatus, "get_explain_status")

    def update_settings(self, settings: ExplainSettings) -> ExplainStatus:
        return ExplainStatus(
            available=True,
            model=settings.model,
            session_spent_usd=0.0,
            session_cap_usd=settings.session_cap_usd,
        )

    def estimate(self, request: Any, bundle: Any) -> ExplainEstimate:
        return _example(ExplainEstimate, "estimate_explanation", page=request.page)

    def explain(self, request: Any, bundle: Any) -> ExplainResponse:
        if bundle.drivers is None:
            raise AnalysisNotReady("Run Drivers first.")
        return _example(ExplainResponse, "explain", language=request.language)


@pytest.fixture
def calls() -> dict[str, Any]:
    """What the fakes were called with."""
    return {}


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch, calls: dict[str, Any]) -> None:
    def simulate(config: Any, *, dataset_id: str, name: str, progress: Any) -> Dataset:
        progress(0.5, "simulating")
        ds = tiny_dataset(dataset_id, source="simulated")
        ds.name = name
        ds.truth = _example(SimulationTruth, "get_truth")
        return ds

    def summary(ds: Dataset, analyses: Any) -> DatasetSummary:
        return _example(
            DatasetSummary,
            "get_dataset",
            id=ds.id,
            name=ds.name,
            source=ds.source,
            analyses=analyses,
            capabilities=ds.capabilities(),
        )

    def series(ds: Dataset, product_id: str) -> ProductSeries:
        if product_id != "p1":
            raise NotFound(f"No product {product_id!r}.")
        return _example(ProductSeries, "get_product_series")

    def fit(ds: Dataset, config: Any, *, progress: Any) -> DriversFit:
        progress(0.5, "fitting")
        if ds.name == "make-it-fail":
            raise RuntimeError("singular matrix")
        return DriversFit(
            result=_example(DriversResult, "get_drivers", dataset_id=ds.id),
            models={"M4": "fitted-model"},
        )

    def validation(ds: Dataset, config: Any, *, drivers: Any, progress: Any) -> ValidationResult:
        calls["validation_drivers"] = drivers
        return _example(ValidationResult, "get_validation", dataset_id=ds.id)

    def check_fit(fit: DriversFit) -> None:
        assert fit.models == {"M4": "fitted-model"}

    def what_if(ds: Dataset, fit: DriversFit, request: Any) -> WhatIfResult:
        check_fit(fit)
        return _example(WhatIfResult, "run_what_if")

    def best(ds: Dataset, fit: DriversFit, request: Any) -> BestPriceResult:
        check_fit(fit)
        return _example(BestPriceResult, "run_best_price")

    def table(ds: Dataset, fit: DriversFit, request: Any) -> BestPriceTable:
        check_fit(fit)
        return _example(BestPriceTable, "run_best_price_table")

    def save_upload(uploads: Path, filename: str, content: bytes) -> str:
        calls["upload"] = (filename, content)
        return "file1"

    def build(uploads: Path, request: Any, *, dataset_id: str) -> Dataset:
        ds = tiny_dataset(dataset_id)
        ds.name = request.name
        return ds

    def overview_of(ds: Dataset, dataset_summary: DatasetSummary) -> DatasetOverview:
        return _example(DatasetOverview, "get_overview", dataset=dataset_summary)

    forecast = for_dataset(CompetitorForecastResult, "get_competitor_forecast")

    def preview(uploads: Path, file_id: str, table: str, sheet: Any) -> ImportFilePreview:
        return _example(ImportFilePreview, "upload_import_file", file_id=file_id, table=table)

    def load_sample(data_dir: Path, sample_id: str, *, dataset_id: str, progress: Any) -> Dataset:
        return tiny_dataset(dataset_id, source="sample")

    def manifest(bundle: Any) -> ExportManifest:
        return ExportManifest(
            dataset_id=bundle.summary.id,
            filename="pricelab-test.xlsx",
            sheets=[ExportSheet(name="What-if", available=bool(bundle.what_ifs))],
        )

    patches: list[tuple[Any, str, Any]] = [
        (sim, "simulate_market", simulate),
        (overview, "dataset_summary", summary),
        (overview, "dataset_overview", overview_of),
        (overview, "list_products", returning_list(ProductInfo, "list_products")),
        (overview, "product_series", series),
        (forward, "fit_drivers", fit),
        (accuracy, "run_accuracy", for_dataset(AccuracyResult, "get_accuracy")),
        (reverse, "run_competitor_forecast", forecast),
        (montecarlo, "run_validation", validation),
        (optimize, "what_if", what_if),
        (optimize, "best_price", best),
        (optimize, "best_price_table", table),
        (ingest, "table_infos", returning_list(TableInfo, "get_import_schema")),
        (ingest, "save_upload", save_upload),
        (ingest, "preview_upload", preview),
        (ingest, "validate_import", lambda *args: _example(ValidationReport, "validate_import")),
        (ingest, "build_dataset", build),
        (ingest, "list_samples", returning_list(SampleInfo, "list_samples")),
        (ingest, "load_sample", load_sample),
        (export, "export_manifest", manifest),
        (export, "build_workbook", lambda bundle: b"PK-fake-workbook"),
    ]  # fmt: skip
    for module, name, fake in patches:
        monkeypatch.setattr(module, name, fake)


@pytest.fixture
def client(settings: Settings, fakes: None) -> Iterator[TestClient]:
    services = AppServices(settings, explainer_factory=FakeExplainer)  # type: ignore[arg-type,return-value]
    with TestClient(create_app(settings, services)) as test_client:
        yield test_client


def wait_for_job(client: TestClient, job: dict[str, Any], timeout: float = 10.0) -> JobStatus:
    deadline = time.monotonic() + timeout
    while True:
        status = JobStatus.model_validate(client.get(f"/api/jobs/{job['id']}").json())
        if status.state in ("succeeded", "failed", "cancelled"):
            return status
        assert time.monotonic() < deadline, f"job {status.kind} did not finish"
        time.sleep(0.02)


def simulate(client: TestClient) -> str:
    response = client.post("/api/datasets/simulate", json={"n_products": 20})
    assert response.status_code == 202
    status = wait_for_job(client, response.json())
    assert status.state == "succeeded"
    assert status.dataset_id is not None
    return status.dataset_id


def run(client: TestClient, dataset_id: str, analysis: str) -> JobStatus:
    response = client.post(f"/api/datasets/{dataset_id}/analyses/{analysis}", json={})
    assert response.status_code == 202, response.text
    return wait_for_job(client, response.json())


# ---------------------------------------------------------------------------------- tests


def test_health_reports_ai_availability(client: TestClient) -> None:
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["ai_available"] is True


def test_unknown_routes_and_datasets_give_json_errors(client: TestClient) -> None:
    assert client.get("/api/no-such-thing").status_code == 404
    response = client.get("/api/datasets/abc123/overview")
    assert response.status_code == 404
    assert response.json()["code"] == "not_found"


def test_invalid_body_gives_error_response(client: TestClient) -> None:
    response = client.post("/api/datasets/simulate", json={"n_days": 5})
    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "invalid_input"
    assert "n_days" in body["detail"]


def test_simulate_then_browse_the_dataset(client: TestClient) -> None:
    dataset_id = simulate(client)
    listed = client.get("/api/datasets").json()
    assert [d["id"] for d in listed] == [dataset_id]
    summary = client.get(f"/api/datasets/{dataset_id}").json()
    assert summary["name"] == "Simulated market (seed 42)"
    assert {a["status"] for a in summary["analyses"]} == {"not_run"}
    assert client.get(f"/api/datasets/{dataset_id}/overview").status_code == 200
    assert len(client.get(f"/api/datasets/{dataset_id}/products").json()) > 0
    assert client.get(f"/api/datasets/{dataset_id}/products/p1/series").status_code == 200
    assert client.get(f"/api/datasets/{dataset_id}/products/nope/series").status_code == 404
    assert client.get(f"/api/datasets/{dataset_id}/truth").status_code == 200


def test_analysis_lifecycle(client: TestClient) -> None:
    dataset_id = simulate(client)
    not_ready = client.get(f"/api/datasets/{dataset_id}/analyses/drivers")
    assert not_ready.status_code == 409
    assert not_ready.json()["code"] == "analysis_not_ready"

    for analysis, kind in [
        ("drivers", "drivers"),
        ("accuracy", "accuracy"),
        ("competitor-forecast", "competitor_forecast"),
        ("validation", "validation"),
    ]:
        status = run(client, dataset_id, analysis)
        assert status.state == "succeeded", status.error
        assert status.kind == kind
        assert status.dataset_id == dataset_id
        result = client.get(f"/api/datasets/{dataset_id}/analyses/{analysis}")
        assert result.status_code == 200
        assert result.json()["dataset_id"] == dataset_id

    states = client.get(f"/api/datasets/{dataset_id}").json()["analyses"]
    assert {s["kind"]: s["status"] for s in states} == {
        "drivers": "ready",
        "accuracy": "ready",
        "competitor_forecast": "ready",
        "validation": "ready",
    }


def test_validation_reuses_the_drivers_result(client: TestClient, calls: dict[str, Any]) -> None:
    dataset_id = simulate(client)
    run(client, dataset_id, "drivers")
    run(client, dataset_id, "validation")
    assert calls["validation_drivers"].dataset_id == dataset_id


def test_validation_needs_simulated_data(client: TestClient) -> None:
    dataset_id = commit_upload(client)
    response = client.post(f"/api/datasets/{dataset_id}/analyses/validation", json={})
    assert response.status_code == 409
    assert response.json()["code"] == "not_simulated"
    assert client.get(f"/api/datasets/{dataset_id}/truth").json()["code"] == "not_simulated"


def test_failed_analysis_is_reported(client: TestClient) -> None:
    dataset_id = commit_upload(client, name="make-it-fail")
    status = run(client, dataset_id, "drivers")
    assert status.state == "failed"
    assert status.error is not None
    assert "(RuntimeError: singular matrix)" in status.error
    states = {s["kind"]: s for s in client.get(f"/api/datasets/{dataset_id}").json()["analyses"]}
    assert states["drivers"]["status"] == "failed"
    assert states["drivers"]["error"] == status.error


def test_scenarios_need_drivers_then_work(client: TestClient) -> None:
    dataset_id = simulate(client)
    body = {"product_id": "p1"}
    blocked = client.post(f"/api/datasets/{dataset_id}/what-if", json=body)
    assert blocked.status_code == 409
    assert blocked.json()["code"] == "analysis_not_ready"

    run(client, dataset_id, "drivers")
    assert client.post(f"/api/datasets/{dataset_id}/what-if", json=body).status_code == 200
    assert client.post(f"/api/datasets/{dataset_id}/best-price", json=body).status_code == 200
    table = client.post(f"/api/datasets/{dataset_id}/best-price/table", json={})
    assert table.status_code == 200
    # The what-if was stored, so the export manifest sees it.
    sheets = client.get(f"/api/datasets/{dataset_id}/export/manifest").json()["sheets"]
    assert sheets == [{"name": "What-if", "available": True, "reason": None}]


def test_fitted_models_survive_a_restart(settings: Settings, fakes: None) -> None:
    first = AppServices(settings, explainer_factory=FakeExplainer)  # type: ignore[arg-type,return-value]
    with TestClient(create_app(settings, first)) as client:
        dataset_id = simulate(client)
        run(client, dataset_id, "drivers")
    second = AppServices(settings, explainer_factory=FakeExplainer)  # type: ignore[arg-type,return-value]
    with TestClient(create_app(settings, second)) as client:
        response = client.post(f"/api/datasets/{dataset_id}/what-if", json={"product_id": "p1"})
        assert response.status_code == 200


def commit_upload(client: TestClient, name: str = "my upload") -> str:
    files = {"file": ("sales.csv", b"date,sku,qty\n2025-01-01,p1,3\n", "text/csv")}
    preview = client.post("/api/imports/files", files=files, data={"table": "own_sales"})
    assert preview.status_code == 201, preview.text
    request = {
        "name": name,
        "tables": [{"file_id": preview.json()["file_id"], "table": "own_sales", "mapping": {}}],
    }
    assert client.post("/api/imports/validate", json=request).status_code == 200
    committed = client.post("/api/imports/commit", json=request)
    assert committed.status_code == 201
    return committed.json()["id"]


def test_upload_flow(client: TestClient, calls: dict[str, Any]) -> None:
    assert len(client.get("/api/imports/schema").json()) == 4
    dataset_id = commit_upload(client)
    assert calls["upload"] == ("sales.csv", b"date,sku,qty\n2025-01-01,p1,3\n")
    assert client.get(f"/api/datasets/{dataset_id}").json()["name"] == "my upload"
    preview = client.get("/api/imports/files/file1", params={"table": "products"})
    assert preview.json()["table"] == "products"


def test_samples(client: TestClient) -> None:
    sample_id = client.get("/api/samples").json()[0]["id"]
    status = wait_for_job(client, client.post(f"/api/samples/{sample_id}/load").json())
    assert status.state == "succeeded"
    assert client.get(f"/api/datasets/{status.dataset_id}").json()["source"] == "sample"
    assert client.post("/api/samples/unknown/load").status_code == 404


def test_export_download(client: TestClient) -> None:
    dataset_id = simulate(client)
    response = client.get(f"/api/datasets/{dataset_id}/export.xlsx")
    assert response.status_code == 200
    assert response.content == b"PK-fake-workbook"
    assert 'filename="pricelab-test.xlsx"' in response.headers["content-disposition"]


def test_explain_endpoints(client: TestClient) -> None:
    dataset_id = simulate(client)
    request = {"dataset_id": dataset_id, "page": "drivers", "language": "ka"}
    assert client.get("/api/explain/status").json()["available"] is True
    assert client.post("/api/explain/estimate", json=request).json()["page"] == "drivers"
    assert client.post("/api/explain", json=request).status_code == 409  # no drivers yet
    run(client, dataset_id, "drivers")
    assert client.post("/api/explain", json=request).json()["language"] == "ka"
    updated = client.put(
        "/api/explain/settings", json={"model": "claude-haiku-5-5", "session_cap_usd": 0.5}
    )
    assert updated.json()["model"] == "claude-haiku-5-5"


def test_jobs_listing_and_cancel(client: TestClient) -> None:
    simulate(client)
    jobs = client.get("/api/jobs").json()
    assert len(jobs) == 1
    cancelled = client.post(f"/api/jobs/{jobs[0]['id']}/cancel")
    assert cancelled.json()["state"] == "succeeded"  # already finished: nothing to cancel
    assert client.get("/api/jobs/nope").status_code == 404


def test_delete_dataset(client: TestClient) -> None:
    dataset_id = simulate(client)
    assert client.delete(f"/api/datasets/{dataset_id}").status_code == 204
    assert client.get(f"/api/datasets/{dataset_id}").status_code == 404
