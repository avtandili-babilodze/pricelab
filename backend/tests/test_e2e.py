"""End to end through the HTTP API with the real models: nothing is faked except Claude.

One small simulated market goes through every screen's calls in the order a user would make
them: simulate -> overview -> drivers -> what-if -> best price (+ table) -> accuracy ->
competitor forecast -> validation -> export -> explain. A second test loads the committed real
sample (the FreshRetailNet extract) and runs every analysis that applies to real data.

Claude is replaced by a fake client behind the real explanation service, so the summaries,
prompt, cost estimate and cache run for real but no request leaves the machine.
"""

from __future__ import annotations

import io
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from pricelab.explain.claude import CredentialCheck
from pricelab.explain.service import ExplainService
from pricelab.main import create_app
from pricelab.schema import (
    AccuracyResult,
    BestPriceResult,
    BestPriceTable,
    CompetitorForecastResult,
    DatasetOverview,
    DatasetSummary,
    DriversResult,
    ExplainResponse,
    ExportManifest,
    JobStatus,
    ProductSeries,
    ValidationResult,
    WhatIfResult,
)
from pricelab.services import AppServices
from pricelab.settings import Settings
from tests.explain.fake_claude import FakeClient

JOB_TIMEOUT_S = 240.0


@pytest.fixture
def fake_claude() -> FakeClient:
    return FakeClient()


@pytest.fixture
def client(settings: Settings, fake_claude: FakeClient) -> Iterator[TestClient]:
    def explainer() -> ExplainService:
        return ExplainService(
            model=settings.ai_model,
            session_cap_usd=settings.ai_session_cap_usd,
            cache_dir=settings.cache_dir / "explain",
            client_factory=lambda: fake_claude,
            credential_probe=lambda: CredentialCheck(available=True, source="test"),
        )

    services = AppServices(settings, explainer_factory=explainer)  # type: ignore[arg-type]
    with TestClient(create_app(settings, services)) as test_client:
        yield test_client


def run_job(client: TestClient, response: Any) -> JobStatus:
    assert response.status_code == 202, response.text
    job_id = response.json()["id"]
    deadline = time.monotonic() + JOB_TIMEOUT_S
    while True:
        status = JobStatus.model_validate(client.get(f"/api/jobs/{job_id}").json())
        if status.state in ("succeeded", "failed", "cancelled"):
            assert status.state == "succeeded", f"{status.kind} job: {status.error}"
            return status
        assert time.monotonic() < deadline, f"{status.kind} job did not finish"
        time.sleep(0.05)


def ok(response: Any) -> Any:
    assert response.status_code == 200, response.text
    return response.json()


def run_analysis(client: TestClient, dataset_id: str, kind: str, config: dict[str, Any]) -> Any:
    url = f"/api/datasets/{dataset_id}/analyses/{kind}"
    run_job(client, client.post(url, json=config))
    return ok(client.get(url))


def test_simulated_market_through_every_screen(client: TestClient, fake_claude: FakeClient) -> None:
    # Data: simulate a small market.
    config = {"n_products": 24, "n_days": 420, "seed": 11}
    job = run_job(client, client.post("/api/datasets/simulate", json=config))
    assert job.dataset_id is not None
    ds = job.dataset_id
    summary = DatasetSummary.model_validate(ok(client.get(f"/api/datasets/{ds}")))
    assert summary.source == "simulated"
    assert summary.capabilities.has_truth
    assert {a.status for a in summary.analyses} == {"not_run"}

    # Overview and product history.
    overview = DatasetOverview.model_validate(ok(client.get(f"/api/datasets/{ds}/overview")))
    assert summary.n_products == 24
    assert overview.kpis.total_units > 0
    products = ok(client.get(f"/api/datasets/{ds}/products"))
    product_id = products[0]["product_id"]
    series = ProductSeries.model_validate(
        ok(client.get(f"/api/datasets/{ds}/products/{product_id}/series"))
    )
    assert len(series.points) > 300

    # Scenario screens need the drivers first.
    blocked = client.post(f"/api/datasets/{ds}/what-if", json={"product_id": product_id})
    assert blocked.status_code == 409
    assert blocked.json()["code"] == "analysis_not_ready"

    # Drivers: the whole model ladder.
    drivers = DriversResult.model_validate(run_analysis(client, ds, "drivers", {}))
    fitted = {m.model_id for m in drivers.models if m.status == "ok"}
    assert {"M0", "M1", "M2"} <= fitted
    primary = next(m for m in drivers.models if m.model_id == drivers.primary_model_id)
    elasticities = [e for e in primary.estimates if e.term.startswith("elasticity:")]
    assert elasticities
    assert all(e.estimate < 0 and e.ci_low <= e.estimate <= e.ci_high for e in elasticities)

    # What-if: a 10% price cut sells more than the baseline.
    baseline = WhatIfResult.model_validate(
        ok(client.post(f"/api/datasets/{ds}/what-if", json={"product_id": product_id}))
    )
    cut = WhatIfResult.model_validate(
        ok(
            client.post(
                f"/api/datasets/{ds}/what-if",
                json={"product_id": product_id, "price": 0.9 * baseline.baseline_inputs.price},
            )
        )
    )
    sales = cut.change.sales_pct
    assert sales.mean > 0
    assert sales.lo <= sales.mean <= sales.hi

    # Best price for one product and for a category.
    best = BestPriceResult.model_validate(
        ok(client.post(f"/api/datasets/{ds}/best-price", json={"product_id": product_id}))
    )
    low, high = best.recommended_range.lo, best.recommended_range.hi
    assert low <= best.recommended_price <= high
    assert best.curve
    table = BestPriceTable.model_validate(
        ok(
            client.post(
                f"/api/datasets/{ds}/best-price/table",
                json={"category": products[0]["category"], "n_draws": 50},
            )
        )
    )
    assert table.rows

    # Accuracy and the competitor forecast.
    accuracy = AccuracyResult.model_validate(
        run_analysis(client, ds, "accuracy", {"holdout_weeks": 4})
    )
    wape = {m.model_id: m.wape for m in accuracy.metrics}
    assert wape["glm"] < wape["seasonal_naive"]
    forecast = CompetitorForecastResult.model_validate(
        run_analysis(client, ds, "competitor-forecast", {})
    )
    assert forecast.available
    assert forecast.forecast

    # Validation: truth comparison plus a tiny Monte Carlo study.
    validation = ValidationResult.model_validate(
        run_analysis(
            client,
            ds,
            "validation",
            {"n_markets": 5, "n_products": 12, "n_days": 150, "scenarios": ["censoring"]},
        )
    )
    assert validation.single_run
    assert validation.monte_carlo

    # Every analysis is now ready.
    summary = DatasetSummary.model_validate(ok(client.get(f"/api/datasets/{ds}")))
    assert {a.status for a in summary.analyses} == {"ready"}

    # Export: every sheet available, and the workbook opens.
    manifest = ExportManifest.model_validate(ok(client.get(f"/api/datasets/{ds}/export/manifest")))
    assert all(sheet.available for sheet in manifest.sheets), manifest.sheets
    download = client.get(f"/api/datasets/{ds}/export.xlsx")
    assert download.status_code == 200
    assert manifest.filename in download.headers["content-disposition"]
    workbook = load_workbook(io.BytesIO(download.content), read_only=True)
    assert len(workbook.sheetnames) == len(manifest.sheets)

    # Explain: a real summary and prompt, a fake Claude; the second click is served from cache.
    request = {"dataset_id": ds, "page": "drivers", "language": "en"}
    estimate = ok(client.post("/api/explain/estimate", json=request))
    assert estimate["estimated_cost_usd"] > 0
    first = ExplainResponse.model_validate(ok(client.post("/api/explain", json=request)))
    second = ExplainResponse.model_validate(ok(client.post("/api/explain", json=request)))
    assert first.text
    assert not first.cached
    assert second.cached
    assert second.cost_usd == 0
    assert fake_claude.n_calls == 1
    prompt = str(fake_claude.last_request()["messages"])
    assert "SIMULATED" in prompt


def test_real_sample_through_every_real_data_screen(client: TestClient, settings: Settings) -> None:
    samples = ok(client.get("/api/samples"))
    sample = next(s for s in samples if s["local"])
    job = run_job(client, client.post(f"/api/samples/{sample['id']}/load"))
    ds = job.dataset_id
    summary = DatasetSummary.model_validate(ok(client.get(f"/api/datasets/{ds}")))
    assert summary.source == "sample"
    assert not summary.capabilities.has_truth

    ok(client.get(f"/api/datasets/{ds}/overview"))
    drivers = DriversResult.model_validate(run_analysis(client, ds, "drivers", {}))
    assert drivers.primary_model_id in {"M1", "M2"}
    product_id = ok(client.get(f"/api/datasets/{ds}/products"))[0]["product_id"]
    ok(client.post(f"/api/datasets/{ds}/what-if", json={"product_id": product_id}))
    best = client.post(
        f"/api/datasets/{ds}/best-price", json={"product_id": product_id, "unit_cost": 0.6}
    )
    assert best.status_code == 200, best.text

    # The 90-day history is too short for the default 8-week test window: it is shortened.
    accuracy = AccuracyResult.model_validate(run_analysis(client, ds, "accuracy", {}))
    assert accuracy.config.holdout_weeks < 8
    assert "holdout_shortened" in {n.code for n in accuracy.notices}

    # No competitor data: the forecast says so instead of failing.
    forecast = CompetitorForecastResult.model_validate(
        run_analysis(client, ds, "competitor-forecast", {})
    )
    assert not forecast.available

    # Validation needs simulated data.
    refused = client.post(f"/api/datasets/{ds}/analyses/validation", json={})
    assert refused.status_code == 409
    assert refused.json()["code"] == "not_simulated"
    assert Path(settings.data_dir).exists()
