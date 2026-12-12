"""The numbers-only summaries: right numbers, nothing raw, and a clear 'not ready'."""

from __future__ import annotations

import json
import math
from typing import Any, get_args

import pytest

from pricelab.errors import AnalysisNotReady
from pricelab.explain.summaries import build_summary
from pricelab.schema import Estimate, ExplainPage, ModelFit, Notice, ResultBundle
from tests.explain.example_bundles import empty_bundle, full_bundle

PAGES: tuple[ExplainPage, ...] = get_args(ExplainPage)

# Keys that would carry raw or per-row data; none may appear in any summary.
RAW_KEYS = {"rows", "points", "curve", "daily_totals", "forecast", "calibration", "monte_carlo"}


def _walk_keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in _walk_keys(v)}
    if isinstance(value, list):
        return {k for v in value for k in _walk_keys(v)}
    return set()


def _walk_numbers(value: Any) -> list[float]:
    if isinstance(value, bool):
        return []
    if isinstance(value, int | float):
        return [float(value)]
    if isinstance(value, dict):
        return [n for v in value.values() for n in _walk_numbers(v)]
    if isinstance(value, list):
        return [n for v in value for n in _walk_numbers(v)]
    return []


@pytest.mark.parametrize("page", PAGES)
def test_every_page_summarises_the_examples(page: ExplainPage) -> None:
    summary = build_summary(page, full_bundle())
    text = json.dumps(summary, allow_nan=False)  # raises on NaN or infinity
    assert summary["page"] == page
    assert summary["data"]["simulated"] is True
    assert all(math.isfinite(n) for n in _walk_numbers(summary))
    assert not RAW_KEYS & _walk_keys(summary)
    assert len(text) < 4000, "summaries must stay compact"


@pytest.mark.parametrize("page", PAGES)
def test_missing_result_raises_not_ready(page: ExplainPage) -> None:
    with pytest.raises(AnalysisNotReady):
        build_summary(page, empty_bundle())


@pytest.mark.parametrize("page", PAGES)
def test_summary_is_deterministic(page: ExplainPage) -> None:
    assert build_summary(page, full_bundle()) == build_summary(page, full_bundle())


def test_real_data_is_not_flagged_simulated() -> None:
    summary = build_summary("drivers", full_bundle(source="upload"))
    assert summary["data"]["simulated"] is False
    assert summary["data"]["source"] == "uploaded file"


@pytest.mark.parametrize(
    ("price_unit", "currency", "expected"),
    [
        ("currency", "GEL", "Georgian lari (GEL)"),
        ("currency", "CHF", "CHF"),
        ("currency", None, "unknown currency"),
        ("share_of_list_price", None, "share of the list price"),
    ],
)
def test_money_unit_names_what_prices_are_in(
    price_unit: str, currency: str | None, expected: str
) -> None:
    """The real sample's prices are shares of the list price: never call them lari."""
    bundle = full_bundle(source="sample")
    bundle.summary = bundle.summary.model_copy(
        update={"price_unit": price_unit, "currency": currency}
    )
    summary = build_summary("best_price", bundle)
    assert summary["data"]["money_unit"] == expected
    assert not any(key.endswith("_gel") for key in summary["recommendation"])


def test_drivers_summary_numbers() -> None:
    bundle = full_bundle()
    assert bundle.drivers is not None
    summary = build_summary("drivers", bundle)
    primary = summary["primary_model"]
    m4 = next(m for m in bundle.drivers.models if m.model_id == "M4")
    tvs = next(e for e in m4.estimates if e.term == "elasticity:TVs")

    assert primary["id"] == bundle.drivers.primary_model_id == "M4"
    assert len(primary["own_price_elasticity"]) == len(bundle.summary.categories)
    row = next(r for r in primary["own_price_elasticity"] if r["category"] == "TVs")
    assert row["estimate"] == pytest.approx(tvs.estimate, abs=5e-4)
    assert row["ci95"] == pytest.approx([tvs.ci_low, tvs.ci_high], abs=5e-4)
    assert row["true"] == tvs.true_value
    # The naive model is kept for contrast, the others compactly.
    assert summary["naive_M0_own_price_elasticity"][0]["category"] == "all products"
    assert set(summary["other_models_own_price_elasticity"]) == {"M1", "M2", "M3"}
    assert "dropped_terms" not in summary  # every core term was estimated


def test_drivers_event_lifts_are_percentages_with_true_lift() -> None:
    bundle = full_bundle()
    assert bundle.drivers is not None
    summary = build_summary("drivers", bundle)
    lift = next(
        r for r in summary["primary_model"]["event_lifts"] if r["name"] == "Black Friday week"
    )
    m4 = next(m for m in bundle.drivers.models if m.model_id == "M4")
    est = next(e for e in m4.estimates if e.term == "event:black_friday")
    assert lift["lift_pct"] == pytest.approx(est.effect_pct, abs=0.05)
    assert est.true_value is not None
    assert lift["true_lift_pct"] == pytest.approx(100 * math.expm1(est.true_value), abs=0.05)


def _without_competitor_terms(bundle: ResultBundle) -> ResultBundle:
    assert bundle.drivers is not None
    competitor_groups = {"cross_price", "competitor_stockout"}
    models: list[ModelFit] = []
    for fit in bundle.drivers.models:
        kept: list[Estimate] = [e for e in fit.estimates if e.group not in competitor_groups]
        models.append(fit.model_copy(update={"estimates": kept}))
    models[3] = models[3].model_copy(
        update={"status": "skipped", "status_reason": "Too few categories.", "estimates": []}
    )
    notice = Notice(
        level="warning",
        code="no_competitor_data",
        message="No competitor data: competitor terms are dropped from the models.",
    )
    drivers = bundle.drivers.model_copy(update={"models": models, "notices": [notice]})
    bundle.drivers = drivers
    return bundle


def test_drivers_summary_reports_dropped_terms_and_skipped_models() -> None:
    summary = build_summary("drivers", _without_competitor_terms(full_bundle()))
    assert summary["dropped_terms"] == ["competitor price effects", "competitor stockout effect"]
    assert summary["models_not_fitted"] == [
        {
            "id": "M3",
            "name": "Shrunk per-category",
            "status": "skipped",
            "reason": "Too few categories.",
        }
    ]
    assert any("competitor terms are dropped" in n for n in summary["notices"])
    assert "competitor_price_effect" not in summary["primary_model"]  # empty lists are dropped


def test_best_price_summary_aggregates_the_table() -> None:
    bundle = full_bundle()
    assert bundle.best_price is not None
    assert bundle.best_price_table is not None
    summary = build_summary("best_price", bundle)
    rec = summary["recommendation"]
    assert rec["recommended_price_money"] == bundle.best_price.recommended_price
    assert summary["data"]["money_unit"] == "Georgian lari (GEL)"
    assert rec["stopped_by"] == "upper search bound"  # the example sits on the +20% guardrail
    assert rec["outside_observed_prices"] is True
    assert rec["change_vs_current_pct"] == pytest.approx(20.0, abs=0.05)

    table = summary["category_table"]
    rows = bundle.best_price_table.rows
    assert table["products"] == len(rows)
    by_category = {r["category"]: r for r in table["by_category"]}
    assert set(by_category) == {r.category for r in rows}
    for category, record in by_category.items():
        changes = [
            r.change_pct for r in rows if r.category == category and r.change_pct is not None
        ]
        assert record["products"] == len(changes)
        assert record["raise"] + record["cut"] + record["keep"] == len(changes)
        assert record["raise"] == sum(c >= 0.5 for c in changes)
    biggest = max(rows, key=lambda r: abs(r.change_pct or 0.0))
    assert table["largest_changes"][0]["product"] == biggest.name
    assert table["warnings"]["extrapolation"] == sum(
        "extrapolation" in r.warning_codes for r in rows
    )


def test_best_price_summary_with_only_the_table() -> None:
    bundle = full_bundle()
    bundle.best_price = None
    summary = build_summary("best_price", bundle)
    assert "recommendation" not in summary
    assert "category_table" in summary


def test_competitor_forecast_summary() -> None:
    bundle = full_bundle()
    result = bundle.competitor_forecast
    assert result is not None
    summary = build_summary("competitor_forecast", bundle)
    top = max(result.forecast, key=lambda c: c.probability)
    assert summary["forecast_cells"] == len(result.forecast)
    assert len(summary["highest_probabilities"]) == 5
    assert summary["highest_probabilities"][0]["probability_pct"] == pytest.approx(
        100 * top.probability, abs=0.05
    )
    by_competitor = {r["competitor"]: r for r in summary["by_competitor"]}
    for name, record in by_competitor.items():
        cells = [c.probability for c in result.forecast if c.competitor == name]
        assert record["mean_probability_pct"] == pytest.approx(
            100 * sum(cells) / len(cells), abs=0.05
        )
    assert summary["chosen_model"] == "LightGBM"
    assert len(summary["what_drives_discount_depth"]) == len(result.drivers)


def test_competitor_forecast_without_competitor_data() -> None:
    bundle = full_bundle()
    assert bundle.competitor_forecast is not None
    bundle.competitor_forecast = bundle.competitor_forecast.model_copy(
        update={
            "available": False,
            "unavailable_reason": "No competitor data in this dataset.",
            "forecast": [],
            "metrics": [],
            "drivers": [],
            "calibration": [],
        }
    )
    summary = build_summary("competitor_forecast", bundle)
    assert summary["available"] is False
    assert summary["unavailable_reason"] == "No competitor data in this dataset."
    assert "backtest_metrics" not in summary


def test_accuracy_summary() -> None:
    bundle = full_bundle()
    result = bundle.accuracy
    assert result is not None
    summary = build_summary("accuracy", bundle)
    assert summary["lowest_wape_model"] == min(result.metrics, key=lambda m: m.wape).label
    glm = next(m for m in summary["metrics"] if m["id"] == "glm")
    glm_metrics = next(m for m in result.metrics if m.model_id == "glm")
    assert glm["wape_pct"] == pytest.approx(100 * glm_metrics.wape, abs=0.05)
    actual = sum(p.actual for p in result.daily_totals)
    lightgbm = sum(p.lightgbm for p in result.daily_totals)
    assert summary["test_period_total_units"]["actual"] == pytest.approx(actual, abs=0.05)
    assert summary["test_period_total_error_pct"]["lightgbm"] == pytest.approx(
        100 * (lightgbm / actual - 1), abs=0.05
    )
    assert len(summary["top_lightgbm_features"]) == 5
