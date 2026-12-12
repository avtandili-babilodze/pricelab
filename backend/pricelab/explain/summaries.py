"""Compact, numbers-only summaries of one page's stored result: what the AI is allowed to see.

The AI never sees raw data (no sales rows, no price histories). For each page it gets a small
JSON object built here from the `ResultBundle`: estimates with their 95% intervals, metrics,
aggregated tables and the analysis' own notes. Labels (category, product and competitor names)
are included because the explanation must name things; everything else is a number.

Conventions, so that the prompt's reading rules apply everywhere:
- keys ending in `_pct` are in percent (35.0 means 35%); fractions are converted to percent;
- keys ending in `_money` are prices, costs or profits in the unit named by `data.money_unit`
  (a currency, or a share of the list price for the real sample);
- `ci95` is the 95% interval `[low, high]`;
- `true` / `true_*` are the simulator's true values (simulated data only).

Numbers are rounded (3 decimals for coefficients, 1 for percentages, 2 for money): the extra
digits carry no information, cost tokens, and invite false precision in the explanation.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import pandas as pd

from pricelab.errors import AnalysisNotReady
from pricelab.schema import (
    AccuracyResult,
    BestPriceResult,
    BestPriceTable,
    CompetitorForecastResult,
    DatasetSummary,
    DriversResult,
    Estimate,
    ExplainPage,
    Interval,
    ModelFit,
    Notice,
    ResultBundle,
)

Summary = dict[str, Any]

_SOURCE_LABELS = {
    "simulated": "simulated market",
    "upload": "uploaded file",
    "sample": "public sample dataset",
}

# Term groups a complete forward model estimates; absent from every fitted model = dropped.
_CORE_GROUPS = {
    "own_price": "own-price elasticity",
    "cross_price": "competitor price effects",
    "event": "holiday and event lifts",
    "competitor_stockout": "competitor stockout effect",
    "own_stock": "own low-stock effect",
}
_OTHER_EFFECT_GROUPS = ("competitor_stockout", "own_stock", "control_function", "other")

_TOP_CELLS = 5
_TOP_CHANGES = 3
_TOP_FEATURES = 5
_UNCHANGED_PCT = 0.5
"""A recommended change smaller than this (in %) counts as 'keep the price'."""


# --------------------------------------------------------------------------- rounding helpers


def _num(value: float | None, digits: int = 3) -> float | None:
    """Round, mapping None and non-finite values to None (JSON has no NaN)."""
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)


def _pct(fraction: float | None, digits: int = 1) -> float | None:
    """A fraction (0.412) as a percentage (41.2)."""
    return None if fraction is None else _num(100.0 * fraction, digits)


def _ci(low: float | None, high: float | None, digits: int = 3) -> list[float] | None:
    lo, hi = _num(low, digits), _num(high, digits)
    return None if lo is None or hi is None else [lo, hi]


def _interval(interval: Interval | None, digits: int = 2) -> dict[str, Any] | None:
    if interval is None:
        return None
    return {"mean": _num(interval.mean, digits), "ci95": _ci(interval.lo, interval.hi, digits)}


def _lift_pct(log_effect: float | None) -> float | None:
    """A log-scale effect b as a percentage lift 100 * (exp(b) - 1)."""
    return None if log_effect is None else _num(100.0 * math.expm1(log_effect), 1)


def _compact(record: dict[str, Any]) -> dict[str, Any]:
    """Drop keys whose value is None or empty: absent means unknown, and it saves tokens."""
    return {key: value for key, value in record.items() if value is not None and value != []}


def _notices(notices: Iterable[Notice]) -> list[str]:
    return [f"{n.level}: {n.message}" for n in notices]


# --------------------------------------------------------------------------- common block

_CURRENCY_NAMES = {
    "GEL": "Georgian lari (GEL)",
    "USD": "US dollars (USD)",
    "EUR": "euros (EUR)",
    "GBP": "pounds sterling (GBP)",
}
SHARE_OF_LIST_PRICE = "share of the list price"
UNKNOWN_CURRENCY = "unknown currency"


def money_unit(summary: DatasetSummary) -> str:
    """What the `_money` numbers are measured in (the prompt says how to read each value)."""
    if summary.price_unit == "share_of_list_price":
        return SHARE_OF_LIST_PRICE
    if summary.currency is None:
        return UNKNOWN_CURRENCY
    return _CURRENCY_NAMES.get(summary.currency, summary.currency)


def data_block(summary: DatasetSummary) -> dict[str, Any]:
    """What the data is: source (simulated or real), period, size and available inputs."""
    caps = summary.capabilities
    return {
        "simulated": summary.source == "simulated",
        "source": _SOURCE_LABELS[summary.source],
        "frequency": summary.frequency,
        "period": [summary.start_date.isoformat(), summary.end_date.isoformat()],
        "money_unit": money_unit(summary),
        "periods": summary.n_periods,
        "products": summary.n_products,
        "categories": list(summary.categories),
        "competitors": len(summary.competitors),
        "has_competitor_data": caps.has_competitors,
        "has_stock_data": caps.has_stock,
        "has_unit_costs": caps.has_cost,
        "has_true_values": caps.has_truth,
    }


def build_summary(page: ExplainPage, bundle: ResultBundle) -> Summary:
    """The numbers-only summary of the page's latest result.

    Raises `AnalysisNotReady` when the page has no stored result yet.
    """
    data = data_block(bundle.summary)
    if page == "drivers":
        if bundle.drivers is None:
            raise AnalysisNotReady("Run Drivers first: there is no drivers result to explain.")
        return drivers_summary(bundle.drivers, data)
    if page == "best_price":
        if bundle.best_price is None and bundle.best_price_table is None:
            raise AnalysisNotReady(
                "Compute a best price first: there is no recommendation to explain."
            )
        return best_price_summary(bundle.best_price, bundle.best_price_table, data)
    if page == "competitor_forecast":
        if bundle.competitor_forecast is None:
            raise AnalysisNotReady(
                "Run Competitor forecast first: there is no forecast to explain."
            )
        return competitor_forecast_summary(bundle.competitor_forecast, data)
    if bundle.accuracy is None:
        raise AnalysisNotReady("Run Accuracy first: there is no backtest to explain.")
    return accuracy_summary(bundle.accuracy, data)


# --------------------------------------------------------------------------- drivers


def _coefficient(e: Estimate) -> dict[str, Any]:
    """An elasticity-type term: the coefficient itself is the number to read."""
    return _compact(
        {
            "category": e.category or "all products",
            "estimate": _num(e.estimate),
            "ci95": _ci(e.ci_low, e.ci_high),
            "true": _num(e.true_value),
        }
    )


def _lift(e: Estimate) -> dict[str, Any]:
    """A log-link indicator term: read as a percentage lift 100 * (exp(b) - 1)."""
    lift = e.effect_pct if e.effect_pct is not None else _lift_pct(e.estimate)
    return _compact(
        {
            "name": e.label,
            "lift_pct": _num(lift, 1),
            "ci95_pct": _ci(e.effect_pct_ci_low, e.effect_pct_ci_high, 1),
            "true_lift_pct": _lift_pct(e.true_value),
        }
    )


def _other_effect(e: Estimate) -> dict[str, Any]:
    record = {
        "name": e.label,
        "estimate": _num(e.estimate),
        "ci95": _ci(e.ci_low, e.ci_high),
        "true": _num(e.true_value),
    }
    if e.effect_pct is not None:
        record["lift_pct"] = _num(e.effect_pct, 1)
        record["lift_ci95_pct"] = _ci(e.effect_pct_ci_low, e.effect_pct_ci_high, 1)
    return _compact(record)


def _by_group(fit: ModelFit, *groups: str) -> list[Estimate]:
    return [e for e in fit.estimates if e.group in groups]


def _primary_model(result: DriversResult) -> ModelFit:
    fitted = [m for m in result.models if m.status == "ok"]
    if not fitted:
        raise AnalysisNotReady(
            "No drivers model fitted successfully, so there is nothing to explain."
        )
    return next((m for m in fitted if m.model_id == result.primary_model_id), fitted[-1])


def drivers_summary(result: DriversResult, data: dict[str, Any]) -> Summary:
    """The primary model in full, other models' elasticities for contrast, and what was dropped."""
    primary = _primary_model(result)
    fitted = [m for m in result.models if m.status == "ok"]
    summary: Summary = {
        "page": "drivers",
        "data": data,
        "primary_model": _compact(
            {
                "id": primary.model_id,
                "name": primary.name,
                "method": primary.method,
                "observations": primary.n_obs,
                "own_price_elasticity": [_coefficient(e) for e in _by_group(primary, "own_price")],
                "competitor_price_effect": [
                    _coefficient(e) for e in _by_group(primary, "cross_price")
                ],
                "event_lifts": [_lift(e) for e in _by_group(primary, "event")],
                "other_effects": [
                    _other_effect(e) for e in _by_group(primary, *_OTHER_EFFECT_GROUPS)
                ],
            }
        ),
    }
    naive = next((m for m in fitted if m.model_id == "M0"), None)
    if naive is not None and naive is not primary:
        summary["naive_M0_own_price_elasticity"] = [
            _coefficient(e) for e in _by_group(naive, "own_price")
        ]
    others = [m for m in fitted if m is not primary and m is not naive]
    if others:
        summary["other_models_own_price_elasticity"] = {
            m.model_id: {
                (e.category or "all products"): _num(e.estimate) for e in _by_group(m, "own_price")
            }
            for m in others
        }
    not_fitted = [
        _compact({"id": m.model_id, "name": m.name, "status": m.status, "reason": m.status_reason})
        for m in result.models
        if m.status != "ok"
    ]
    if not_fitted:
        summary["models_not_fitted"] = not_fitted
    present = {e.group for m in fitted for e in m.estimates}
    dropped = [label for group, label in _CORE_GROUPS.items() if group not in present]
    if dropped:
        summary["dropped_terms"] = dropped
    if result.notices:
        summary["notices"] = _notices(result.notices)
    return summary


# --------------------------------------------------------------------------- best price


def _guardrail_stop(result: BestPriceResult) -> str | None:
    """Whether the optimum sits on a search bound: then the guardrail, not demand, stopped it."""
    tolerance = 1e-3 * max(result.recommended_price, 1e-9)
    if abs(result.recommended_price - result.price_bounds.max) <= tolerance:
        return "upper search bound"
    if abs(result.recommended_price - result.price_bounds.min) <= tolerance:
        return "lower search bound"
    return None


def _recommendation(result: BestPriceResult) -> dict[str, Any]:
    observed = result.observed_price_range
    change = 100.0 * (result.recommended_price / result.current_price - 1.0)
    return _compact(
        {
            "product": result.product.name,
            "category": result.product.category,
            "model": result.model_id,
            "period_days": result.days,
            "start_date": result.start_date.isoformat(),
            "current_price_money": _num(result.current_price, 2),
            "unit_cost_money": _num(result.unit_cost, 2),
            "elasticity_used": _num(result.elasticity_used),
            "recommended_price_money": _num(result.recommended_price, 2),
            "recommended_price_ci95_money": _ci(
                result.recommended_range.lo, result.recommended_range.hi, 2
            ),
            "change_vs_current_pct": _num(change, 1),
            "expected_profit_money": _interval(result.expected_profit),
            "current_profit_money": _interval(result.current_profit),
            "profit_change_pct": _interval(result.profit_change_pct, 1),
            "closed_form_price_money": _num(result.closed_form_price, 2),
            "search_bounds_money": [
                _num(result.price_bounds.min, 2),
                _num(result.price_bounds.max, 2),
            ],
            "observed_price_range_money": [_num(observed.min, 2), _num(observed.max, 2)],
            "stopped_by": _guardrail_stop(result),
            "outside_observed_prices": not observed.min <= result.recommended_price <= observed.max,
            "notices": _notices(result.notices) or None,
        }
    )


def _category_table(table: BestPriceTable) -> dict[str, Any]:
    rows = pd.DataFrame([row.model_dump() for row in table.rows])
    out: dict[str, Any] = {
        "model": table.model_id,
        "products": len(table.rows),
        "guardrails": {
            "max_change_pct": table.guardrails.max_change_pct,
            "min_margin_pct": table.guardrails.min_margin_pct,
        },
    }
    if rows.empty:
        return out
    priced = rows[rows["change_pct"].notna()]
    out["products_with_recommendation"] = len(priced)
    if not priced.empty:
        change = priced["change_pct"].astype(float)
        by_category = (
            priced.assign(
                raise_=change >= _UNCHANGED_PCT,
                cut=change <= -_UNCHANGED_PCT,
            )
            .groupby("category", sort=True)
            .agg(
                products=("product_id", "size"),
                median_change_pct=("change_pct", "median"),
                median_profit_change_pct=("profit_change_pct", "median"),
                raise_price=("raise_", "sum"),
                cut_price=("cut", "sum"),
            )
            .reset_index()
        )
        by_category["keep_price"] = (
            by_category["products"] - by_category["raise_price"] - by_category["cut_price"]
        )
        out["by_category"] = [
            _compact(
                {
                    "category": r.category,
                    "products": int(r.products),
                    "median_change_pct": _num(r.median_change_pct, 1),
                    "median_profit_change_pct": _num(r.median_profit_change_pct, 1),
                    "raise": int(r.raise_price),
                    "cut": int(r.cut_price),
                    "keep": int(r.keep_price),
                }
            )
            for r in by_category.itertuples(index=False)
        ]
        largest = priced.loc[change.abs().sort_values(ascending=False).index[:_TOP_CHANGES]]
        out["largest_changes"] = [
            _compact(
                {
                    "product": r.name,
                    "category": r.category,
                    "change_pct": _num(r.change_pct, 1),
                    "profit_change_pct": _num(r.profit_change_pct, 1),
                }
            )
            for r in largest.itertuples(index=False)
        ]
    warnings = rows["warning_codes"].explode().dropna()
    if not warnings.empty:
        out["warnings"] = {str(k): int(v) for k, v in warnings.value_counts().sort_index().items()}
    if table.notices:
        out["notices"] = _notices(table.notices)
    return out


def best_price_summary(
    result: BestPriceResult | None, table: BestPriceTable | None, data: dict[str, Any]
) -> Summary:
    """The latest single recommendation and the latest category table, aggregated."""
    summary: Summary = {"page": "best_price", "data": data}
    if result is not None:
        summary["recommendation"] = _recommendation(result)
    if table is not None:
        summary["category_table"] = _category_table(table)
    return summary


# --------------------------------------------------------------------------- competitor forecast


def _calibration_gap_pct(result: CompetitorForecastResult) -> float | None:
    """Mean |predicted - observed| over the chosen model's calibration bins, weighted by size."""
    bins = [b for b in result.calibration if b.model_id == result.chosen_model and b.n > 0]
    total = sum(b.n for b in bins)
    if total == 0:
        return None
    gap = sum(b.n * abs(b.mean_predicted - b.observed_rate) for b in bins) / total
    return _pct(gap)


def competitor_forecast_summary(result: CompetitorForecastResult, data: dict[str, Any]) -> Summary:
    """Backtest metrics, discount drivers, and the forecast aggregated by competitor."""
    summary: Summary = {
        "page": "competitor_forecast",
        "data": data,
        "available": result.available,
    }
    if not result.available:
        summary["unavailable_reason"] = result.unavailable_reason
        return summary
    labels = {m.model_id: m.label for m in result.metrics}
    summary.update(
        _compact(
            {
                "forecast_origin": result.as_of.isoformat() if result.as_of else None,
                "horizon_weeks": result.config.horizon_weeks,
                "discount_threshold_pct": _pct(result.config.discount_threshold),
                "backtest_weeks": result.config.holdout_weeks,
                "chosen_model": labels.get(result.chosen_model, result.chosen_model)
                if result.chosen_model
                else None,
                "backtest_metrics": [
                    _compact(
                        {
                            "model": m.label,
                            "auc": _num(m.auc),
                            "brier": _num(m.brier),
                            "log_loss": _num(m.log_loss),
                            "test_cases": m.n_test,
                            "positive_rate_pct": _pct(m.positive_rate),
                        }
                    )
                    for m in result.metrics
                ],
                "chosen_model_calibration_gap_pct": _calibration_gap_pct(result),
                "what_drives_discount_depth": [
                    _compact(
                        {
                            "driver": e.label,
                            "estimate": _num(e.estimate),
                            "ci95": _ci(e.ci_low, e.ci_high),
                            "p_value": _num(e.p_value, 4),
                        }
                    )
                    for e in result.drivers
                ],
            }
        )
    )
    if result.forecast:
        summary.update(_forecast_cells(result))
    if result.notes:
        summary["notes"] = list(result.notes)
    if result.notices:
        summary["notices"] = _notices(result.notices)
    return summary


def _forecast_cells(result: CompetitorForecastResult) -> dict[str, Any]:
    cells = pd.DataFrame([c.model_dump() for c in result.forecast])
    top = cells.sort_values("probability", ascending=False, kind="stable").head(_TOP_CELLS)
    by_competitor = (
        cells.groupby("competitor", sort=True)
        .agg(
            mean_probability=("probability", "mean"),
            max_probability=("probability", "max"),
            mean_base_rate=("base_rate", "mean"),
        )
        .reset_index()
    )
    return {
        "forecast_cells": len(cells),
        "highest_probabilities": [
            _compact(
                {
                    "competitor": r.competitor,
                    "category": r.category,
                    "week_start": r.week_start.isoformat(),
                    "probability_pct": _pct(r.probability),
                    "base_rate_pct": _pct(r.base_rate),
                    "expected_depth_pct": _pct(r.expected_depth)
                    if pd.notna(r.expected_depth)
                    else None,
                }
            )
            for r in top.itertuples(index=False)
        ],
        "by_competitor": [
            {
                "competitor": r.competitor,
                "mean_probability_pct": _pct(r.mean_probability),
                "max_probability_pct": _pct(r.max_probability),
                "mean_base_rate_pct": _pct(r.mean_base_rate),
            }
            for r in by_competitor.itertuples(index=False)
        ],
    }


# --------------------------------------------------------------------------- accuracy


def accuracy_summary(result: AccuracyResult, data: dict[str, Any]) -> Summary:
    """Backtest metrics per model, test-period totals and the top LightGBM features."""
    metrics = [
        _compact(
            {
                "model": m.label,
                "id": m.model_id,
                "wape_pct": _pct(m.wape),
                "rmse": _num(m.rmse),
                "mae": _num(m.mae),
                "bias_pct": _pct(m.bias),
                "coverage_80_pct": _pct(m.coverage_80),
                "coverage_95_pct": _pct(m.coverage_95),
                "test_points": m.n_test,
            }
        )
        for m in result.metrics
    ]
    summary: Summary = {
        "page": "accuracy",
        "data": data,
        "train_period": [result.train_start.isoformat(), result.train_end.isoformat()],
        "test_period": [result.test_start.isoformat(), result.test_end.isoformat()],
        "test_weeks": result.config.holdout_weeks,
        "rolling_origins": result.config.rolling_origins,
        "glm_model": result.config.glm_model,
        "metrics": metrics,
    }
    if result.metrics:
        best = min(result.metrics, key=lambda m: m.wape)
        summary["lowest_wape_model"] = best.label
    if result.daily_totals:
        totals = pd.DataFrame([p.model_dump() for p in result.daily_totals]).drop(columns="date")
        sums = totals.sum()
        actual = float(sums["actual"])
        summary["test_period_total_units"] = {name: _num(float(v), 1) for name, v in sums.items()}
        if actual > 0:
            summary["test_period_total_error_pct"] = {
                name: _num(100.0 * (float(v) / actual - 1.0), 1)
                for name, v in sums.items()
                if name != "actual"
            }
    if result.feature_importance:
        top = sorted(result.feature_importance, key=lambda f: f.importance, reverse=True)
        summary["top_lightgbm_features"] = [
            {"feature": f.feature, "share_of_gain_pct": _pct(f.importance)}
            for f in top[:_TOP_FEATURES]
        ]
    if result.notes:
        summary["notes"] = list(result.notes)
    if result.notices:
        summary["notices"] = _notices(result.notices)
    return summary
