"""Generate `contract/examples/*.json`: one realistic example response per API operation.

The examples are built as pydantic objects, so they always match the contract, and from a fixed
seed, so re-running the script gives identical files. They are *illustrative* numbers shaped like
real results (the frontend uses them as mocks), not output of the real models.

Run from the repository root:  .venv/Scripts/python scripts/make_examples.py
"""

from __future__ import annotations

import json
import math
import sys
import zlib
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))

from pydantic import BaseModel  # noqa: E402

from pricelab.retail_calendar import build_calendar, event_label, event_spans  # noqa: E402
from pricelab.schema import (  # noqa: E402
    TABLES,
    AccuracyConfig,
    AccuracyResult,
    AnalysisState,
    BestPriceResult,
    BestPriceRow,
    BestPriceTable,
    CalibrationBin,
    Capabilities,
    CategoryStats,
    ChangeSummary,
    ClassifierMetrics,
    ColumnInfo,
    ColumnMappingEntry,
    CompetitorForecastConfig,
    CompetitorForecastResult,
    CompetitorPoint,
    CompetitorSeries,
    DatasetOverview,
    DatasetSummary,
    DiscountForecastCell,
    DriversResult,
    Estimate,
    ExplainEstimate,
    ExplainResponse,
    ExplainStatus,
    ExportManifest,
    ExportSheet,
    FeatureImportance,
    ForecastMetrics,
    Guardrails,
    Health,
    ImportFilePreview,
    ImportRequest,
    ImportTable,
    Interval,
    JobStatus,
    ModelEstimate,
    ModelFit,
    MonteCarloRow,
    MonteCarloSummary,
    Notice,
    OutcomeSummary,
    OverviewKpis,
    PredVsActualPoint,
    PriceRange,
    ProductInfo,
    ProductSeries,
    ProfitCurvePoint,
    ResolvedScenario,
    SampleInfo,
    ScenarioInfo,
    SeriesPoint,
    SimulationConfig,
    SimulationTruth,
    TableInfo,
    TruthComparison,
    ValidationCheck,
    ValidationConfig,
    ValidationIssue,
    ValidationReport,
    ValidationResult,
    WhatIfRequest,
    WhatIfResult,
)

OUT = REPO / "contract" / "examples"
rng = np.random.default_rng(7)

CONFIG = SimulationConfig()
CATEGORIES = [c.name for c in CONFIG.categories]
COMPETITORS = [c.name for c in CONFIG.competitors]
START = CONFIG.start_date
END = START + timedelta(days=CONFIG.n_days - 1)
NOW = datetime(2026, 12, 12, 10, 30, tzinfo=UTC)
SIM_ID, UPLOAD_ID, SAMPLE_ID = "a1b2c3d4e5f6", "f6e5d4c3b2a1", "0a1b2c3d4e5f"

TRUE_ELASTICITY = {c.name: c.elasticity for c in CONFIG.categories}
TRUE_CROSS = {c.name: c.cross_elasticity for c in CONFIG.categories}
TRUE_EVENTS = {
    "new_year": 0.10,
    "pre_new_year": 0.45,
    "black_friday": 0.60,
    "easter": -0.05,
    "valentines_day": 0.15,
    "back_to_school": 0.20,
    "womens_day": 0.12,
    "independence_day": 0.05,
}
TRUE_RHO = CONFIG.competitor_stockout_effect


def r(x: float, digits: int = 4) -> float:
    return round(float(x), digits)


def write(name: str, payload: BaseModel | list[BaseModel]) -> None:
    if isinstance(payload, list):
        data = [item.model_dump(mode="json") for item in payload]
    else:
        data = payload.model_dump(mode="json")
    path = OUT / f"{name}.json"
    text = json.dumps(data, indent=2, ensure_ascii=False)
    if len(text) > 100_000:  # long time series: keep the file small
        text = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


# ------------------------------------------------------------------------------- datasets


def analyses(ready: bool, *, validation: bool = True) -> list[AnalysisState]:
    kinds = ["drivers", "accuracy", "competitor_forecast", "validation"]
    return [
        AnalysisState(
            kind=kind,  # type: ignore[arg-type]
            status="ready" if ready and (validation or kind != "validation") else "not_run",
            job_id=f"job{i:09d}" if ready else None,
            updated_at=NOW - timedelta(minutes=10 * (4 - i)) if ready else None,
        )
        for i, kind in enumerate(kinds)
    ]


SIM_SUMMARY = DatasetSummary(
    id=SIM_ID,
    name="Simulated market (seed 42)",
    source="simulated",
    created_at=NOW - timedelta(hours=1),
    frequency="daily",
    start_date=START,
    end_date=END,
    n_periods=CONFIG.n_days,
    n_products=CONFIG.n_products,
    n_rows=CONFIG.n_days * CONFIG.n_products,
    price_unit="currency",
    currency="GEL",
    categories=CATEGORIES,
    competitors=COMPETITORS,
    capabilities=Capabilities(
        has_competitors=True, has_stock=True, has_cost=True, has_truth=True, has_events=True
    ),
    analyses=analyses(True),
    notices=[
        Notice(
            level="info",
            code="simulated_data",
            message="Simulated data: results prove the method, not facts about a real market.",
        )
    ],
)

UPLOAD_SUMMARY = DatasetSummary(
    id=UPLOAD_ID,
    name="my_shop_sales.xlsx",
    source="upload",
    created_at=NOW - timedelta(days=2),
    frequency="weekly",
    start_date=date(2025, 1, 6),
    end_date=date(2026, 11, 30),
    n_periods=100,
    n_products=48,
    n_rows=4704,
    price_unit="currency",
    currency="GEL",
    categories=["all"],
    competitors=[],
    capabilities=Capabilities(
        has_competitors=False, has_stock=False, has_cost=True, has_truth=False, has_events=True
    ),
    analyses=analyses(False),
    notices=[
        Notice(
            level="warning",
            code="no_competitor_data",
            message="No competitor data: competitor terms are dropped from the models.",
        ),
        Notice(
            level="warning",
            code="no_stock_data",
            message="No stock data: the stockout correction (M2) is skipped.",
        ),
    ],
)

SAMPLE_SUMMARY = DatasetSummary(
    id=SAMPLE_ID,
    name="FreshRetailNet-50K sample (300 series)",
    source="sample",
    created_at=NOW - timedelta(days=1),
    frequency="daily",
    start_date=date(2024, 3, 28),
    end_date=date(2024, 6, 25),
    n_periods=90,
    n_products=300,
    n_rows=27000,
    price_unit="share_of_list_price",
    currency=None,
    categories=["Fresh produce", "Dairy", "Bakery", "Meat"],
    competitors=[],
    capabilities=Capabilities(
        has_competitors=False, has_stock=True, has_cost=False, has_truth=False, has_events=True
    ),
    analyses=analyses(True, validation=False),
    notices=[
        Notice(
            level="info",
            code="real_sample",
            message="Real fresh-grocery data from China, not Georgian electronics.",
        )
    ],
)


def events_in_range() -> list:
    return event_spans(build_calendar(START, END))


# ------------------------------------------------------------------------------- products

BRANDS = ["Norvik", "Altair", "Kestrel", "Lumio", "Vantor", "Orbis"]
PRODUCT_NAMES = {
    "TVs": ['55" 4K TV', '65" QLED TV', '43" Full HD TV', '75" Mini-LED TV'],
    "Fridges": [
        "Fridge-freezer 340 L",
        "Side-by-side fridge 600 L",
        "Mini fridge 90 L",
        "Fridge 250 L",
    ],
    "Washing machines": ["Washer 8 kg", "Washer-dryer 9 kg", "Slim washer 6 kg", "Washer 10 kg"],
    "Air conditioners": [
        "Split AC 12000 BTU",
        "Split AC 18000 BTU",
        "Inverter AC 9000 BTU",
        "Portable AC",
    ],
    "Small kitchen": ["Blender 1.5 L", "Air fryer 5 L", "Electric kettle", "Coffee machine"],
    "Phones": ["Phone X 128 GB", "Phone X 256 GB", "Phone Lite 64 GB", "Phone Pro 512 GB"],
}


def make_products() -> list[ProductInfo]:
    products = []
    for cat_cfg in CONFIG.categories:
        for j, name in enumerate(PRODUCT_NAMES[cat_cfg.name]):
            price = math.exp(rng.uniform(math.log(cat_cfg.price_low), math.log(cat_cfg.price_high)))
            price = round(price / 10) * 10 - 1 if price > 100 else round(price) - 0.1
            pid = f"P{len(products) + 1:03d}"
            products.append(
                ProductInfo(
                    product_id=pid,
                    name=name,
                    category=cat_cfg.name,
                    brand=BRANDS[(len(products) + j) % len(BRANDS)],
                    unit_cost=r(price * rng.uniform(0.62, 0.75), 2),
                    n_periods=CONFIG.n_days,
                    mean_price=r(price * 0.95, 2),
                    mean_units=r(math.exp(rng.normal(0.8, 0.6)) * (300 / price) ** 0.5, 3),
                    discount_frequency=r(rng.uniform(0.12, 0.3)),
                    stockout_rate=r(rng.uniform(0.02, 0.12)),
                )
            )
    return products


PRODUCTS = make_products()
FOCUS = PRODUCTS[0]  # the TV used in single-product examples


def make_series() -> ProductSeries:
    """Two years of one product: discounts around events, competitor reactions, stockouts."""
    cal = build_calendar(START, END)
    event_days = {d.date(): e for d, e in zip(cal["date"], cal["event"], strict=True)}
    list_price = 1299.0
    points, comp_points = [], {c: [] for c in COMPETITORS}
    stock, shock = 40.0, 0.0
    for t in range(CONFIG.n_days):
        day = START + timedelta(days=t)
        event = event_days.get(day)
        promo = event in ("black_friday", "pre_new_year") or (t % 61) < 6
        depth = (0.15 if event == "black_friday" else 0.10) if promo else 0.0
        price = round(list_price * (1 - depth), 2)
        shock = 0.6 * shock + rng.normal(0, 0.15)
        lift = TRUE_EVENTS.get(event or "", 0.0)
        lam = 1.6 * math.exp(lift + shock + TRUE_ELASTICITY["TVs"] * math.log(price / list_price))
        demand = float(rng.negative_binomial(4, 4 / (4 + lam)))
        sold = min(demand, stock)
        points.append(
            SeriesPoint(
                date=day,
                price=price,
                original_price=list_price,
                discount_depth=r(depth),
                units_sold=sold,
                stock_on_hand=stock,
                is_stockout=demand >= stock,
                true_demand=demand,
            )
        )
        stock -= sold
        if stock < 8 and rng.random() < 0.35:
            stock += 40.0
        for k, cfg in enumerate(CONFIG.competitors):
            lag = 0 if cfg.personality == "leader" else 3
            cdepth = (
                0.12
                if (event_days.get(day - timedelta(days=lag)) in ("black_friday", "pre_new_year"))
                else 0.0
            )
            cdepth = max(cdepth, 0.08 if (t + 11 * k) % 53 < 5 else 0.0)
            original = round(list_price * cfg.price_index, 2)
            comp_points[cfg.name].append(
                CompetitorPoint(
                    date=day,
                    price=round(original * (1 - cdepth), 2),
                    original_price=original,
                    in_stock=bool(rng.random() > cfg.stockout_rate),
                )
            )
    return ProductSeries(
        product=FOCUS,
        points=points,
        competitors=[CompetitorSeries(competitor=c, points=p) for c, p in comp_points.items()],
        events=events_in_range(),
    )


# ------------------------------------------------------------------------------- overview


def make_quality(*, simulated: bool) -> ValidationReport:
    issues = [
        ValidationIssue(
            severity="info",
            code="too_little_data",
            table="own_sales",
            count=3,
            message="3 products sold on fewer than 30 days; their estimates lean on their category.",
            examples=["P141", "P177", "P192"],
        )
    ]
    if not simulated:
        issues.insert(
            0,
            ValidationIssue(
                severity="warning",
                code="price_above_original",
                table="own_sales",
                column="price",
                count=12,
                message="12 rows have a price above the original price; the original price was "
                "raised to the price.",
                examples=["2025-03-03 / P007", "2025-03-10 / P007"],
            ),
        )
    return ValidationReport(
        ok=True,
        frequency="daily",
        n_rows={"own_sales": 146000, "competitor_prices": 584000, "products": 200, "calendar": 92},
        date_start=START,
        date_end=END,
        n_products=200,
        issues=issues,
        capabilities=SIM_SUMMARY.capabilities,
        degraded=[],
    )


def make_overview() -> DatasetOverview:
    by_category = [
        CategoryStats(
            category=c.name,
            n_products=int(200 * c.weight / sum(x.weight for x in CONFIG.categories)),
            mean_price=r(math.sqrt(c.price_low * c.price_high), 2),
            mean_units_per_period=r(rng.uniform(0.6, 4.0), 3),
            discount_frequency=r(rng.uniform(0.14, 0.26)),
            mean_discount_depth=r(rng.uniform(0.08, 0.16)),
            stockout_rate=r(rng.uniform(0.04, 0.10)),
        )
        for c in CONFIG.categories
    ]
    return DatasetOverview(
        dataset=SIM_SUMMARY,
        kpis=OverviewKpis(
            total_units=231840,
            total_revenue=148_920_400.0,
            discount_frequency=0.19,
            mean_discount_depth=0.118,
            stockout_rate=0.067,
            competitor_out_of_stock_rate=0.09,
            mean_gap_to_cheapest_competitor=0.031,
        ),
        by_category=by_category,
        quality=make_quality(simulated=True),
        events=events_in_range(),
    )


# ------------------------------------------------------------------------------- drivers


def est(
    term: str,
    label: str,
    group: str,
    value: float,
    se: float,
    *,
    category: str | None = None,
    truth: float | None = None,
    lift: bool = False,
) -> Estimate:
    lo, hi = value - 1.96 * se, value + 1.96 * se
    z = value / se if se > 0 else 0.0
    p = math.erfc(abs(z) / math.sqrt(2))
    return Estimate(
        term=term,
        label=label,
        group=group,  # type: ignore[arg-type]
        category=category,
        estimate=r(value),
        std_error=r(se),
        ci_low=r(lo),
        ci_high=r(hi),
        p_value=r(max(p, 1e-12), 12),
        effect_pct=r(100 * (math.exp(value) - 1), 2) if lift else None,
        effect_pct_ci_low=r(100 * (math.exp(lo) - 1), 2) if lift else None,
        effect_pct_ci_high=r(100 * (math.exp(hi) - 1), 2) if lift else None,
        true_value=truth,
    )


# How far each model's elasticity sits from the truth in this (default) scenario: a share of the
# true value. M0 omits everything, M1 suffers censoring and endogeneity, M2 only endogeneity.
ELASTICITY_ATTENUATION = {"M1": 0.72, "M2": 0.86, "M3": 0.87, "M4": 1.0}


def model_estimates(model_id: str) -> list[Estimate]:
    if model_id == "M0":
        return [
            est(
                "elasticity:all",
                "Own-price elasticity (all products)",
                "own_price",
                -0.42,
                0.05,
                truth=None,
            )
        ]
    out: list[Estimate] = []
    factor = ELASTICITY_ATTENUATION[model_id]
    for cat, eps in TRUE_ELASTICITY.items():
        se = 0.09 if model_id != "M4" else 0.16
        if model_id == "M3":
            se *= 0.85
        value = eps * factor + rng.normal(0, se * 0.5)
        out.append(
            est(
                f"elasticity:{cat}",
                f"Own-price elasticity: {cat}",
                "own_price",
                value,
                se,
                category=cat,
                truth=eps,
            )
        )
    for cat, kappa in TRUE_CROSS.items():
        value = kappa * (0.8 if model_id == "M1" else 1.0) + rng.normal(0, 0.06)
        out.append(
            est(
                f"cross:{cat}",
                f"Competitor price effect: {cat}",
                "cross_price",
                value,
                0.12,
                category=cat,
                truth=kappa,
            )
        )
    for key, h in TRUE_EVENTS.items():
        value = h * (0.85 if model_id == "M1" else 1.0) + rng.normal(0, 0.02)
        out.append(est(f"event:{key}", event_label(key), "event", value, 0.04, truth=h, lift=True))
    out.append(
        est(
            "rho",
            "Competitors out of stock (share)",
            "competitor_stockout",
            TRUE_RHO * (0.8 if model_id == "M1" else 1.0) + rng.normal(0, 0.03),
            0.07,
            truth=TRUE_RHO,
            lift=True,
        )
    )
    if model_id == "M1":
        out.append(
            est(
                "own_low_stock",
                "Own stock low (flag)",
                "own_stock",
                -0.21,
                0.03,
                truth=0.0,
                lift=True,
            )
        )
    if model_id == "M4":
        out.append(
            est(
                "control_function", "Price shock (control function)", "control_function", 0.38, 0.06
            )
        )
    if model_id in ("M1", "M2", "M4"):
        out.append(
            est(
                "log_theta",
                "Log dispersion θ",
                "dispersion",
                math.log(4.0) + rng.normal(0, 0.03),
                0.04,
                truth=round(math.log(4.0), 4),
            )
        )
    return out


MODEL_INFO = {
    "M0": ("Naive OLS", "OLS of log(1+sales) on log price only, no controls."),
    "M1": (
        "Controlled GLM",
        "Negative-binomial GLM with product fixed effects, seasonality, events, competitor and stock terms; SEs clustered by product.",
    ),
    "M2": (
        "Stockout-corrected GLM",
        "M1 with a censored likelihood: on sold-out days P(demand ≥ sales) replaces P(demand = sales).",
    ),
    "M3": (
        "Shrunk per-category",
        "M2's category elasticities shrunk toward their mean by empirical Bayes.",
    ),
    "M4": (
        "Instrumented (cost shocks)",
        "M2 plus a control function from a first-stage regression of price on supplier-cost shocks.",
    ),
}


def make_drivers() -> DriversResult:
    models = []
    for mid, (name, method) in MODEL_INFO.items():
        estimates = model_estimates(mid)
        models.append(
            ModelFit(
                model_id=mid,  # type: ignore[arg-type]
                name=name,
                method=method,
                status="ok",
                n_obs=146000,
                n_params=len(estimates) + (0 if mid == "M0" else 207),
                log_likelihood=None if mid == "M0" else r(-188400 - 900 * (mid == "M1"), 1),
                aic=None if mid == "M0" else r(2 * (188400 + 230), 1),
                fit_seconds=r({"M0": 0.4, "M1": 6.8, "M2": 21.5, "M3": 0.1, "M4": 27.9}[mid], 2),
                estimates=estimates,
            )
        )
    return DriversResult(
        dataset_id=SIM_ID,
        created_at=NOW - timedelta(minutes=40),
        is_simulated=True,
        primary_model_id="M4",
        models=models,
        notices=[
            Notice(
                level="info",
                code="simulated_data",
                message="Simulated data: true values are shown next to the estimates.",
            ),
        ],
    )


DRIVERS = make_drivers()


# ------------------------------------------------------------------------------- validation


def make_validation() -> ValidationResult:
    single = []
    by_model = {m.model_id: {e.term: e for e in m.estimates} for m in DRIVERS.models}
    for cat, eps in TRUE_ELASTICITY.items():
        term = f"elasticity:{cat}"
        ests = []
        for mid, terms in by_model.items():
            e = terms.get(term) or terms.get("elasticity:all")
            assert e is not None
            assert e.ci_low is not None
            assert e.ci_high is not None
            ests.append(
                ModelEstimate(
                    model_id=mid,
                    estimate=e.estimate,
                    ci_low=e.ci_low,
                    ci_high=e.ci_high,
                    covered=e.ci_low <= eps <= e.ci_high,
                )
            )
        single.append(
            TruthComparison(
                parameter=term,
                label=f"Own-price elasticity: {cat}",
                group="own_price",
                true_value=eps,
                estimates=ests,
            )
        )

    scenarios = [
        ScenarioInfo(
            key="censoring",
            label="Stockouts hide demand",
            description="Frequent stockouts; price does not react to demand shocks.",
            settings={"stockout_level": "high", "price_endogeneity": 0.0},
        ),
        ScenarioInfo(
            key="endogeneity",
            label="Price reacts to demand",
            description="No stockouts; the shop cuts prices when sales are slow.",
            settings={"stockout_level": "none", "price_endogeneity": 1.0},
        ),
    ]
    # (scenario, model) -> (relative bias, coverage)
    behaviour = {
        ("censoring", "M0"): (-0.78, 0.0),
        ("censoring", "M1"): (-0.24, 0.12),
        ("censoring", "M2"): (-0.01, 0.94),
        ("censoring", "M3"): (-0.02, 0.93),
        ("censoring", "M4"): (0.01, 0.95),
        ("endogeneity", "M0"): (-0.81, 0.0),
        ("endogeneity", "M1"): (-0.19, 0.21),
        ("endogeneity", "M2"): (-0.18, 0.23),
        ("endogeneity", "M3"): (-0.18, 0.22),
        ("endogeneity", "M4"): (0.02, 0.94),
    }
    unbiased = {
        ("censoring", "M2"),
        ("censoring", "M3"),
        ("censoring", "M4"),
        ("endogeneity", "M4"),
    }
    rows, summary = [], []
    n = 100
    for sc in ("censoring", "endogeneity"):
        for mid in ("M0", "M1", "M2", "M3", "M4"):
            rb, cov = behaviour[(sc, mid)]
            for cat, eps in TRUE_ELASTICITY.items():
                rb_i = rb + rng.normal(0, 0.01)
                bias = rb_i * abs(eps)
                rows.append(
                    MonteCarloRow(
                        scenario=sc,
                        model_id=mid,
                        parameter=f"elasticity:{cat}",
                        label=f"Own-price elasticity: {cat}",  # type: ignore[arg-type]
                        group="own_price",
                        true_value=eps,
                        mean_estimate=r(eps + bias),
                        bias=r(bias),
                        relative_bias=r(rb_i),
                        rmse=r(math.sqrt(bias**2 + 0.09**2)),
                        coverage_95=r(min(max(cov + rng.normal(0, 0.015), 0), 1), 3),
                        n_runs=n,
                    )
                )
            expected = (sc, mid) in unbiased
            summary.append(
                MonteCarloSummary(
                    scenario=sc,
                    model_id=mid,
                    mean_abs_relative_bias=r(abs(rb)),
                    mean_coverage_95=r(cov, 3),  # type: ignore[arg-type]
                    n_runs=n,
                    n_failed=0,
                    expected_unbiased=expected,
                    passed=True,
                )
            )
    return ValidationResult(
        dataset_id=SIM_ID,
        created_at=NOW - timedelta(minutes=5),
        config=ValidationConfig(n_markets=n),
        single_run=single,
        scenarios=scenarios,
        monte_carlo=rows,
        summary=summary,
        checks=[
            ValidationCheck(
                name="M2 unbiased under censoring",
                passed=True,
                detail="Mean |relative bias| 1%; coverage 94% (target 90-98%).",
            ),
            ValidationCheck(
                name="M4 unbiased under endogeneity",
                passed=True,
                detail="Mean |relative bias| 2%; coverage 94% (target 90-98%).",
            ),
            ValidationCheck(
                name="M0 visibly biased",
                passed=True,
                detail="Elasticity attenuated by about 80% in both scenarios.",
            ),
            ValidationCheck(
                name="M1 visibly biased",
                passed=True,
                detail="Attenuated by 24% (censoring) and 19% (endogeneity).",
            ),
        ],
        explanation=[
            "The naive model (M0) sees that discounted days sell more, but discounts happen before New Year and Black Friday, when demand is high anyway. Without holiday terms it cannot separate the two effects, and with no product effects it compares cheap and expensive products.",
            "The controlled model (M1) fixes that, but it still reads sales as demand. On sold-out days sales stop at the stock level, so the days with the lowest prices look weaker than they were: the elasticity is pulled toward zero. M2 treats those days as 'demand was at least this much', which removes the bias.",
            "When the shop cuts prices because sales are slow, low prices go together with weak demand, and every regression of sales on price mistakes part of that for a small price effect. Supplier-cost shocks move the price but not demand, so M4 uses them as an instrument and recovers the true elasticity.",
        ],
    )


# ------------------------------------------------------------------------------- accuracy


def make_accuracy() -> AccuracyResult:
    test_start = END - timedelta(days=55)
    points = []
    for t in range(56):
        day = test_start + timedelta(days=t)
        base = (
            320
            + 40 * math.sin(2 * math.pi * day.weekday() / 7)
            + (180 if day.month == 12 and day.day >= 15 else 0)
        )
        actual = base * math.exp(rng.normal(0, 0.08))
        points.append(
            PredVsActualPoint(
                date=day,
                actual=r(actual, 1),
                seasonal_naive=r(base * math.exp(rng.normal(0.03, 0.15)), 1),
                glm=r(base * math.exp(rng.normal(0.0, 0.07)), 1),
                lightgbm=r(base * math.exp(rng.normal(0.0, 0.06)), 1),
            )
        )
    return AccuracyResult(
        dataset_id=SIM_ID,
        created_at=NOW - timedelta(minutes=30),
        config=AccuracyConfig(),
        train_start=START,
        train_end=test_start - timedelta(days=1),
        test_start=test_start,
        test_end=END,
        metrics=[
            ForecastMetrics(
                model_id="seasonal_naive",
                label="Seasonal naive (same weekday last year)",
                wape=0.412,
                rmse=2.31,
                mae=1.12,
                bias=0.061,
                coverage_80=None,
                coverage_95=None,
                n_test=11200,
            ),
            ForecastMetrics(
                model_id="glm",
                label="GLM (M2)",
                wape=0.318,
                rmse=1.84,
                mae=0.86,
                bias=-0.012,
                coverage_80=0.79,
                coverage_95=0.942,
                n_test=11200,
            ),
            ForecastMetrics(
                model_id="lightgbm",
                label="LightGBM (Tweedie)",
                wape=0.301,
                rmse=1.77,
                mae=0.82,
                bias=0.008,
                coverage_80=0.74,
                coverage_95=0.903,
                n_test=11200,
            ),
        ],
        daily_totals=points,
        feature_importance=[
            FeatureImportance(feature=f, importance=w)
            for f, w in [
                ("product (base demand)", 0.31),
                ("log relative price", 0.18),
                ("event: pre New Year", 0.11),
                ("cheapest competitor gap", 0.09),
                ("day of week", 0.08),
                ("discount depth", 0.07),
                ("event: Black Friday", 0.06),
                ("competitors out of stock", 0.04),
                ("own stock low", 0.03),
                ("week of year", 0.03),
            ]
        ],
        notes=[
            "LightGBM forecasts slightly better (WAPE 30.1% vs. 31.8%), but its 95% intervals cover only 90% of outcomes; the GLM's cover 94%.",
            "The GLM explains: each coefficient is an elasticity or a lift with an interval. LightGBM's importances say what it uses, not by how much a price change moves sales.",
        ],
    )


# ------------------------------------------------------------------------------- competitor forecast


def make_competitor_forecast() -> CompetitorForecastResult:
    as_of = END
    week1 = as_of + timedelta(days=1)
    cells = []
    for comp in CONFIG.competitors:
        for c, cat in enumerate(CATEGORIES):
            base = 0.18 + 0.04 * c / len(CATEGORIES) + (0.08 if comp.personality == "leader" else 0)
            for w in range(2):
                p = min(
                    0.95,
                    base
                    + (0.35 if w == 0 and comp.personality == "leader" else 0.12)
                    + rng.normal(0, 0.05),
                )
                cells.append(
                    DiscountForecastCell(
                        competitor=comp.name,
                        category=cat,
                        week_start=week1 + timedelta(days=7 * w),
                        probability=r(max(p, 0.02), 3),
                        expected_depth=r(rng.uniform(0.08, 0.18), 3),
                        base_rate=r(base, 3),
                    )
                )
    calibration = []
    for mid in ("logistic", "lightgbm"):
        for b in range(10):
            mean_p = (b + 0.5) / 10
            calibration.append(
                CalibrationBin(
                    model_id=mid,
                    bin_lo=b / 10,
                    bin_hi=(b + 1) / 10,  # type: ignore[arg-type]
                    mean_predicted=r(mean_p, 3),
                    observed_rate=r(min(max(mean_p + rng.normal(0, 0.04), 0), 1), 3),
                    n=int(400 * math.exp(-b / 3)) + 10,
                )
            )
    return CompetitorForecastResult(
        dataset_id=SIM_ID,
        created_at=NOW - timedelta(minutes=20),
        config=CompetitorForecastConfig(),
        available=True,
        as_of=as_of,
        chosen_model="lightgbm",
        drivers=[
            est(
                "days_to_event",
                "Days to next major event (per 7 days)",
                "competitor_behaviour",
                -0.021,
                0.004,
            ),
            est(
                "own_stock_signal",
                "Competitor stock signal (out-of-stock share)",
                "competitor_behaviour",
                -0.034,
                0.011,
            ),
            est(
                "our_lagged_discount",
                "Our discount depth, 7 days earlier",
                "competitor_behaviour",
                0.31,
                0.05,
            ),
            est(
                "days_since_last_discount",
                "Days since their last discount (per 30 days)",
                "competitor_behaviour",
                0.012,
                0.003,
            ),
            est("season_q4", "Season: October-December", "competitor_behaviour", 0.027, 0.006),
        ],
        forecast=cells,
        metrics=[
            ClassifierMetrics(
                model_id="base_rate",
                label="Base rate",
                auc=0.5,
                brier=0.187,
                log_loss=0.562,
                n_test=1152,
                positive_rate=0.27,
            ),
            ClassifierMetrics(
                model_id="last_year",
                label="Same week last year",
                auc=0.63,
                brier=0.241,
                log_loss=None,
                n_test=1152,
                positive_rate=0.27,
            ),
            ClassifierMetrics(
                model_id="logistic",
                label="Logistic regression",
                auc=0.78,
                brier=0.142,
                log_loss=0.451,
                n_test=1152,
                positive_rate=0.27,
            ),
            ClassifierMetrics(
                model_id="lightgbm",
                label="LightGBM",
                auc=0.81,
                brier=0.133,
                log_loss=0.428,
                n_test=1152,
                positive_rate=0.27,
            ),
        ],
        calibration=calibration,
        notes=[
            "Leaders (Rival A, Rival D) discount ahead of events; followers copy within about 3 days."
        ],
    )


# ------------------------------------------------------------------------------- what-if / best price


def iv(mean: float, rel: float, digits: int = 2) -> Interval:
    return Interval(
        mean=r(mean, digits), lo=r(mean * (1 - rel), digits), hi=r(mean * (1 + rel), digits)
    )


def make_what_if() -> WhatIfResult:
    start = END + timedelta(days=1)
    cost = FOCUS.unit_cost or 0.0
    base_inputs = ResolvedScenario(
        product_id=FOCUS.product_id,
        start_date=start,
        days=7,
        price=FOCUS.mean_price,
        original_price=FOCUS.mean_price,
        discount_depth=0.0,
        competitor_price=r(FOCUS.mean_price * 0.98, 2),
        competitor_out_of_stock_share=0.25,
        stock_on_hand=30.0,
        events=["new_year"],
        unit_cost=cost,
    )
    new_price = r(FOCUS.mean_price * 0.9, 2)
    inputs = base_inputs.model_copy(update={"price": new_price, "discount_depth": 0.1})

    def outcome(units: float, price: float) -> OutcomeSummary:
        return OutcomeSummary(
            demand=iv(units * 1.03, 0.2),
            expected_sales=iv(units, 0.18),
            revenue=iv(units * price, 0.18),
            profit=iv(units * (price - cost), 0.25),
            stockout_probability=r(0.04 if units < 15 else 0.11, 3),
        )

    return WhatIfResult(
        product=FOCUS,
        model_id="M4",
        inputs=inputs,
        baseline_inputs=base_inputs,
        scenario=outcome(16.4, new_price),
        baseline=outcome(13.1, FOCUS.mean_price),
        change=ChangeSummary(
            sales_pct=Interval(mean=25.2, lo=17.9, hi=33.0),
            revenue_pct=Interval(mean=12.7, lo=6.1, hi=19.7),
            profit_pct=Interval(mean=-4.8, lo=-12.6, hi=3.4),
        ),
        observed_price_range=PriceRange(
            min=r(FOCUS.mean_price * 0.82, 2), max=r(FOCUS.mean_price * 1.02, 2)
        ),
        notices=[
            Notice(
                level="info",
                code="event_in_scenario",
                message="The scenario week includes New Year (calendar).",
            )
        ],
    )


def make_best_price() -> BestPriceResult:
    cost = FOCUS.unit_cost or 0.0
    eps = -2.05
    current = FOCUS.mean_price
    closed = cost * eps / (1 + eps)
    lo_b, hi_b = current * 0.8, current * 1.2
    curve = []
    for i in range(41):
        p = lo_b + (hi_b - lo_b) * i / 40
        units = 13.1 * (p / current) ** eps
        profit = (p - cost) * units
        curve.append(
            ProfitCurvePoint(
                price=r(p, 2),
                profit_mean=r(profit, 2),
                profit_lo=r(profit * 0.8, 2),
                profit_hi=r(profit * 1.2, 2),
                units_mean=r(units, 3),
            )
        )
    best = max(curve, key=lambda pt: pt.profit_mean)
    cur_profit = (current - cost) * 13.1
    near = [pt.price for pt in curve if pt.profit_mean >= best.profit_mean * 0.99]
    gain = best.profit_mean - cur_profit  # the paired interval below scales with it
    return BestPriceResult(
        product=FOCUS,
        model_id="M4",
        start_date=END + timedelta(days=1),
        days=7,
        current_price=current,
        unit_cost=cost,
        elasticity_used=eps,
        recommended_price=best.price,
        recommended_range=Interval(
            mean=best.price, lo=r(best.price * 0.94, 2), hi=r(best.price * 1.05, 2)
        ),
        expected_profit=iv(best.profit_mean, 0.2),
        current_profit=iv(cur_profit, 0.2),
        profit_gain=Interval(
            mean=r(gain, 2), lo=r(gain * 0.55, 2), hi=r(gain * 1.4, 2)
        ),
        profit_change_pct=Interval(
            mean=r(100 * gain / cur_profit, 2),
            lo=r(100 * gain * 0.55 / cur_profit, 2),
            hi=r(100 * gain * 1.4 / cur_profit, 2),
        ),
        near_optimal_range=PriceRange(min=min(near), max=max(near)),
        closed_form_price=r(closed, 2),
        price_bounds=PriceRange(min=r(lo_b, 2), max=r(hi_b, 2)),
        observed_price_range=PriceRange(min=r(current * 0.82, 2), max=r(current * 1.02, 2)),
        curve=curve,
        notices=[
            Notice(
                level="warning",
                code="extrapolation",
                message="Prices above 1.02x the current price were never observed; the curve there is an extrapolation.",
            )
        ],
    )


def make_best_price_table() -> BestPriceTable:
    rows = []
    for p in PRODUCTS:
        change = rng.normal(2, 6)
        rec = p.mean_price * (1 + change / 100)
        warnings = ["extrapolation"] if abs(change) > 8 else []
        if change >= 19.5:
            warnings.append("at_guardrail")
        rows.append(
            BestPriceRow(
                product_id=p.product_id,
                name=p.name,
                category=p.category,
                current_price=p.mean_price,
                unit_cost=p.unit_cost,
                recommended_price=r(rec, 2),
                range_lo=r(rec * 0.95, 2),
                range_hi=r(rec * 1.05, 2),
                change_pct=r(change, 2),
                profit_change_pct=r(abs(change) * 0.6, 2),
                warning_codes=warnings,
            )
        )
    return BestPriceTable(
        model_id="M4",
        start_date=END + timedelta(days=1),
        days=7,
        guardrails=Guardrails(),
        rows=rows,
    )


# ------------------------------------------------------------------------------- imports


def make_import_schema() -> list[TableInfo]:
    return [
        TableInfo(
            name=spec.name,
            required=spec.required,
            description=spec.description,
            columns=[
                ColumnInfo(name=c.name, kind=c.kind, required=c.required, description=c.description)
                for c in spec.columns
            ],
        )
        for spec in TABLES.values()
    ]


def make_preview() -> ImportFilePreview:
    columns = ["Date", "SKU", "Qty", "Sale Price", "List Price", "Stock", "Store"]
    rows = []
    for t in range(8):
        day = date(2025, 1, 6) + timedelta(weeks=t)
        rows.append(
            {
                "Date": day.isoformat(),
                "SKU": "TV-55-4K",
                "Qty": int(rng.poisson(9)),
                "Sale Price": 1199.0 if t % 4 == 0 else 1299.0,
                "List Price": 1299.0,
                "Stock": int(rng.integers(5, 40)),
                "Store": "Tbilisi Mall",
            }
        )
    mapping = [
        ColumnMappingEntry(target="date", source="Date", required=True, confidence=1.0),
        ColumnMappingEntry(target="product_id", source="SKU", required=True, confidence=0.9),
        ColumnMappingEntry(target="units_sold", source="Qty", required=True, confidence=0.85),
        ColumnMappingEntry(target="price", source="Sale Price", required=True, confidence=0.8),
        ColumnMappingEntry(
            target="original_price", source="List Price", required=False, confidence=0.8
        ),
        ColumnMappingEntry(target="stock_on_hand", source="Stock", required=False, confidence=0.7),
        ColumnMappingEntry(target="cost", source=None, required=False, confidence=0.0),
        ColumnMappingEntry(target="stockout", source=None, required=False, confidence=0.0),
    ]
    return ImportFilePreview(
        file_id="up7c1e9a2b44",
        filename="my_shop_sales.xlsx",
        table="own_sales",
        sheets=["Sales", "Notes"],
        sheet="Sales",
        columns=columns,
        n_rows=4704,
        preview_rows=rows,
        mapping=mapping,
    )


def make_import_report() -> ValidationReport:
    return ValidationReport(
        ok=True,
        frequency="weekly",
        n_rows={"own_sales": 4704},
        date_start=date(2025, 1, 6),
        date_end=date(2026, 11, 30),
        n_products=48,
        issues=[
            ValidationIssue(
                severity="warning",
                code="missing_values",
                table="own_sales",
                column="units_sold",
                count=14,
                message="14 rows have no units sold; they are dropped.",
                examples=["2025-02-03 / TV-55-4K"],
            ),
            ValidationIssue(
                severity="warning",
                code="date_gaps",
                table="own_sales",
                column="date",
                count=2,
                message="2 weeks are missing for every product (2025-08-11, 2025-08-18).",
                examples=["2025-08-11", "2025-08-18"],
            ),
            ValidationIssue(
                severity="info",
                code="too_little_data",
                table="own_sales",
                count=5,
                message="5 products have fewer than 20 weeks of sales.",
                examples=["KT-ELEC-01", "PH-LITE-64"],
            ),
        ],
        capabilities=UPLOAD_SUMMARY.capabilities,
        degraded=[
            "No competitor data: competitor terms are dropped from the models.",
            "No stock data: the stockout correction (M2) is skipped.",
            "No products table: every product is in the category 'all'.",
        ],
    )


# ------------------------------------------------------------------------------- jobs


def job(
    kind: str,
    state: str,
    progress: float,
    message: str,
    dataset_id: str | None,
    *,
    minutes_ago: int = 1,
    error: str | None = None,
) -> JobStatus:
    created = NOW - timedelta(minutes=minutes_ago)
    final = state in ("succeeded", "failed", "cancelled")
    return JobStatus(
        id=f"job{zlib.crc32(f'{kind}:{state}'.encode()) % 10**9:09d}",
        kind=kind,
        state=state,
        progress=progress,  # type: ignore[arg-type]
        message=message,
        dataset_id=dataset_id,
        created_at=created,
        started_at=created + timedelta(seconds=1) if state != "queued" else None,
        finished_at=created + timedelta(seconds=40) if final else None,
        error=error,
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.json"):
        old.unlink()

    write("get_health", Health(status="ok", version="0.1.0", ai_available=True))
    write("get_simulation_defaults", CONFIG)
    write("simulate_dataset", job("simulate", "queued", 0.0, "Queued", None, minutes_ago=0))
    write("simulate_dataset.request", CONFIG)
    write("list_datasets", [SIM_SUMMARY, SAMPLE_SUMMARY, UPLOAD_SUMMARY])
    write("get_dataset", SIM_SUMMARY)
    write("get_overview", make_overview())
    write("list_products", PRODUCTS)
    write("get_product_series", make_series())
    write(
        "get_truth",
        SimulationTruth(
            config=CONFIG,
            elasticity=TRUE_ELASTICITY,
            cross_elasticity=TRUE_CROSS,
            event_lifts=TRUE_EVENTS,
            competitor_stockout_effect=TRUE_RHO,
            dispersion=CONFIG.dispersion,
            demand_shock_ar=CONFIG.demand_shock_ar,
            demand_shock_sd=CONFIG.demand_shock_sd,
            price_endogeneity=CONFIG.price_endogeneity,
            day_of_week=[-0.06, -0.08, -0.05, -0.02, 0.04, 0.12, 0.05],
            competitor_personalities={c.name: c.personality for c in CONFIG.competitors},
            notes=["Illustrative example values."],
        ),
    )

    write("run_drivers", job("drivers", "queued", 0.0, "Queued", SIM_ID, minutes_ago=0))
    write("get_drivers", DRIVERS)
    write("run_accuracy", job("accuracy", "queued", 0.0, "Queued", SIM_ID, minutes_ago=0))
    write("get_accuracy", make_accuracy())
    write(
        "run_competitor_forecast",
        job("competitor_forecast", "queued", 0.0, "Queued", SIM_ID, minutes_ago=0),
    )
    write("get_competitor_forecast", make_competitor_forecast())
    write("run_validation", job("validation", "queued", 0.0, "Queued", SIM_ID, minutes_ago=0))
    write("run_validation.request", ValidationConfig())
    write("get_validation", make_validation())

    what_if_request = WhatIfRequest(product_id=FOCUS.product_id, price=r(FOCUS.mean_price * 0.9, 2))
    write("run_what_if.request", what_if_request)
    write("run_what_if", make_what_if())
    write("run_best_price", make_best_price())
    write("run_best_price_table", make_best_price_table())

    write(
        "list_jobs",
        [
            job("drivers", "running", 0.45, "Fitting M2 (censored likelihood)", SIM_ID),
            job("simulate", "succeeded", 1.0, "Done", SIM_ID, minutes_ago=3),
            job(
                "load_sample",
                "failed",
                0.3,
                "Failed",
                None,
                minutes_ago=9,
                error="Download failed: connection reset.",
            ),
        ],
    )
    write("get_job", job("simulate", "succeeded", 1.0, "Done", SIM_ID))
    write("cancel_job", job("validation", "cancelled", 0.2, "Cancelled", SIM_ID))

    write("get_import_schema", make_import_schema())
    write("upload_import_file", make_preview())
    write("preview_import_file", make_preview())
    import_request = ImportRequest(
        name="my_shop_sales.xlsx",
        tables=[
            ImportTable(
                file_id="up7c1e9a2b44",
                table="own_sales",
                sheet="Sales",
                mapping={
                    "date": "Date",
                    "product_id": "SKU",
                    "units_sold": "Qty",
                    "price": "Sale Price",
                    "original_price": "List Price",
                    "stock_on_hand": "Stock",
                    "cost": None,
                    "stockout": None,
                },
            )
        ],
    )
    write("validate_import.request", import_request)
    write("validate_import", make_import_report())
    write("commit_import", UPLOAD_SUMMARY)
    write(
        "list_samples",
        [
            SampleInfo(
                id="freshretailnet",
                name="FreshRetailNet-50K (sample)",
                description="Real daily sales of fresh groceries with discounts, holidays, promotions and stockout hours.",
                source_url="https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K",
                licence="(example value: the real licence is read from the dataset card)",
                redistributable=False,
                local=False,
                download_mb=None,
                notes=["No competitor data: the app runs in its no-competitor mode."],
            )
        ],
    )
    write("load_sample", job("load_sample", "queued", 0.0, "Queued", None, minutes_ago=0))

    write(
        "get_explain_status",
        ExplainStatus(
            available=True, model="claude-opus-5-5", session_spent_usd=0.05, session_cap_usd=1.0
        ),
    )
    write(
        "update_explain_settings",
        ExplainStatus(
            available=True, model="claude-haiku-5-5", session_spent_usd=0.05, session_cap_usd=0.5
        ),
    )
    write(
        "estimate_explanation",
        ExplainEstimate(
            page="drivers",
            language="en",
            model="claude-opus-5-5",
            input_tokens=2900,
            max_output_tokens=700,
            estimated_cost_usd=0.032,
            cached=False,
            session_spent_usd=0.05,
            session_cap_usd=1.0,
            within_cap=True,
        ),
    )
    write(
        "explain",
        ExplainResponse(
            text=(
                "These results come from simulated data, so they show that the method works rather than describing a real market. "
                "The most complete model (M4) estimates that a 1% price cut raises TV sales by about 2.2% (95% interval 1.9% to 2.5%), "
                "close to the true value of 2.2 that the simulator used. Small kitchen appliances react most strongly, fridges and air "
                "conditioners least. The naive model (M0) suggests sales barely respond to price (about 0.4% per 1%), because it gives "
                "discounts the credit for the extra demand of New Year and Black Friday. Events matter: the pre-New-Year weeks sell "
                "about 57% more at the same price (interval 47% to 67%). When competitors run out of stock, our sales rise. Every number "
                "has an interval; categories with fewer products have wider ones, so treat their estimates with more caution."
            ),
            language="en",
            model="claude-opus-5-5",
            cached=False,
            input_tokens=2874,
            output_tokens=212,
            cost_usd=0.0197,
            session_spent_usd=0.0697,
        ),
    )
    write(
        "get_export_manifest",
        ExportManifest(
            dataset_id=SIM_ID,
            filename="pricelab-simulated-market-seed-42.xlsx",
            sheets=[
                ExportSheet(name="Summary", available=True),
                ExportSheet(name="Drivers", available=True),
                ExportSheet(name="What-if", available=True),
                ExportSheet(name="Best prices", available=True),
                ExportSheet(name="Competitor forecast", available=True),
                ExportSheet(name="Accuracy", available=True),
                ExportSheet(
                    name="Validation",
                    available=False,
                    reason="Run Validation on the Validation page first.",
                ),
            ],
        ),
    )
    print(f"wrote {len(list(OUT.glob('*.json')))} files to {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
