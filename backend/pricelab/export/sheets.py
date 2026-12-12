"""The content of the seven sheets, built from the `ResultBundle`.

Each builder returns a `SheetContent` (see `layout`). A sheet whose result is missing still
exists: it says why it is empty and how to produce it (the same text as the manifest).

Units: values that the contract stores in percent (`effect_pct`, `change_pct`, ...) are divided
by 100 here, so every percentage in the workbook is an Excel fraction with a % format; values
the contract stores as fractions (probabilities, WAPE, coverage) are written as they are. Money
cells carry the dataset's currency (`layout.money_format`); when prices are shares of the list
price, a note on the sheet says so. Text uses `pricelab.text`, so dates read "8 Oct 2025".
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

from pricelab.export.layout import Block, Cell, ChartSpec, Column, Kind, SheetContent, money_format
from pricelab.export.manifest import SHEET_NAMES, is_simulated, missing_reason
from pricelab.schema import (
    BestPriceResult,
    BestPriceTable,
    Estimate,
    Interval,
    ModelFit,
    Notice,
    ResultBundle,
    WhatIfResult,
)
from pricelab.text import CURRENCY_SIGNS, article, count, day, day_range, moment, percent_off

SheetBuilder = Callable[[ResultBundle, datetime], SheetContent]

SOURCE_LABELS = {
    "simulated": "Simulated market",
    "upload": "Uploaded file",
    "sample": "Public sample dataset",
}

_TITLES = {
    "Summary": "PriceLab export",
    "Drivers": "Drivers: what moves sales",
    "What-if": "What-if scenarios",
    "Best prices": "Best prices",
    "Competitor forecast": "Competitor discount forecast",
    "Accuracy": "Forecast accuracy (backtest)",
    "Validation": "Validation: truth vs. estimate",
}

_DESCRIPTIONS = {
    "Summary": "Dataset facts and the contents of this workbook.",
    "Drivers": "Every model's estimates with 95% intervals.",
    "What-if": "Stored scenarios compared with the baseline, with 95% intervals.",
    "Best prices": "The latest recommendation, its profit curve, and the product table.",
    "Competitor forecast": "Discount probabilities, their drivers and backtest metrics.",
    "Accuracy": "Backtest metrics and predicted vs. actual sales.",
    "Validation": "Truth vs. estimate, the Monte Carlo study and its checks.",
}

_POOLED = "All products (pooled)"


# --------------------------------------------------------------------------- helpers


def _fraction(percent: float | None) -> float | None:
    """A value in percent (12.5) as an Excel fraction (0.125)."""
    return None if percent is None else percent / 100.0


def _notice_lines(notices: list[Notice]) -> list[str]:
    return [f"{n.level.capitalize()}: {n.message}" for n in notices]


def _source_line(bundle: ResultBundle) -> str:
    return f"Data: {SOURCE_LABELS[bundle.summary.source]} '{bundle.summary.name}'"


def _base(bundle: ResultBundle, name: str, subtitle: str) -> SheetContent:
    return SheetContent(
        name=name,
        title=_TITLES[name],
        subtitle=f"{_source_line(bundle)} · {subtitle}",
        simulated=is_simulated(bundle),
        money_format=money_format(bundle.summary.price_unit, bundle.summary.currency),
    )


def _price_unit(bundle: ResultBundle) -> str:
    """What the prices of the dataset are measured in, for the Summary sheet."""
    s = bundle.summary
    if s.price_unit == "share_of_list_price":
        return "Share of each product's list price (0.80 = 20% off)"
    if s.currency is None:
        return "Money, currency not stated"
    sign = CURRENCY_SIGNS.get(s.currency)
    return f"{s.currency} ({sign})" if sign else s.currency


def _money_notes(bundle: ResultBundle) -> list[str]:
    """A note for sheets with prices, when the money cells carry no currency."""
    s = bundle.summary
    if s.price_unit == "share_of_list_price":
        return [
            "Prices and unit costs are shares of each product's list price, as the data give "
            "them (0.80 = 20% off); revenue and profit are in the same unit."
        ]
    if s.currency is None:
        return ["Prices, costs, revenue and profit are in the data's own currency (not stated)."]
    return []


def _axis_unit(bundle: ResultBundle) -> str:
    """The unit of money for a chart axis title: " (GEL)", " (share of list price)" or ""."""
    s = bundle.summary
    if s.price_unit == "share_of_list_price":
        return " (share of list price)"
    return f" ({s.currency})" if s.currency else ""


def _unavailable(bundle: ResultBundle, name: str) -> SheetContent:
    content = _base(bundle, name, "not available yet")
    reason = missing_reason(name, bundle)
    content.notes = [f"Not available: {reason}"]
    return content


def _covered(estimate: float | None, low: float | None, high: float | None) -> bool | None:
    if estimate is None or low is None or high is None:
        return None
    return low <= estimate <= high


# --------------------------------------------------------------------------- Summary


def summary_sheet(bundle: ResultBundle, exported_at: datetime) -> SheetContent:
    s = bundle.summary
    caps = s.capabilities
    content = _base(bundle, "Summary", f"exported {moment(exported_at)}")
    content.title = f"PriceLab export: {s.name}"
    content.notes = _notice_lines(s.notices)
    dataset_rows: list[list[object]] = [
        ["Name", s.name],
        ["Dataset id", s.id],
        ["Data source", SOURCE_LABELS[s.source]],
        ["Frequency", s.frequency],
        ["First date", Cell(s.start_date, "date")],
        ["Last date", Cell(s.end_date, "date")],
        ["Periods", Cell(s.n_periods, "int")],
        ["Products", Cell(s.n_products, "int")],
        ["Rows of own sales", Cell(s.n_rows, "int")],
        ["Prices in", _price_unit(bundle)],
        ["Categories", ", ".join(s.categories) or "none"],
        ["Competitors", ", ".join(s.competitors) or "none"],
        ["Competitor prices", caps.has_competitors],
        ["Stock levels", caps.has_stock],
        ["Unit costs", caps.has_cost],
        ["True parameters known", caps.has_truth],
        ["Calendar events in range", caps.has_events],
        ["Dataset created (UTC)", Cell(s.created_at, "datetime")],
        ["Workbook exported (UTC)", Cell(exported_at, "datetime")],
    ]
    produced: dict[str, datetime | None] = {
        "Drivers": bundle.drivers.created_at if bundle.drivers else None,
        "Accuracy": bundle.accuracy.created_at if bundle.accuracy else None,
        "Competitor forecast": (
            bundle.competitor_forecast.created_at if bundle.competitor_forecast else None
        ),
        "Validation": bundle.validation.created_at if bundle.validation else None,
    }
    contents_rows: list[list[object]] = []
    for name in SHEET_NAMES:
        reason = missing_reason(name, bundle)
        when = produced.get(name)
        if when is not None:
            produced_cell = Cell(when, "datetime")
        elif name == "Summary":
            produced_cell = Cell(exported_at, "datetime")
        elif reason is None:
            produced_cell = Cell("latest on-demand result", "text")
        else:
            produced_cell = Cell(None, "text")
        contents_rows.append([name, reason is None, produced_cell, reason or _DESCRIPTIONS[name]])
    content.blocks = [
        Block("Dataset", "SummaryDataset", [Column("Item"), Column("Value")], dataset_rows),
        Block(
            "Contents",
            "SummaryContents",
            [
                Column("Sheet"),
                Column("Available", "bool"),
                Column("Produced (UTC)"),
                Column("Notes"),
            ],
            contents_rows,
        ),
    ]
    return content


# --------------------------------------------------------------------------- Drivers


def _grid_key(e: Estimate) -> str:
    return e.category or _POOLED


def _elasticity_grid(fitted: list[ModelFit], categories: list[str], simulated: bool) -> Block:
    """Own-price elasticity: one row per category, one column per model (and the truth)."""
    own = {
        m.model_id: {_grid_key(e): e for e in m.estimates if e.group == "own_price"} for m in fitted
    }
    found = {key for by_key in own.values() for key in by_key}
    keys = [c for c in categories if c in found] + sorted(found - set(categories))
    columns = [Column("Category")]
    if simulated:
        columns.append(Column("True value", "coef"))
    columns += [Column(m.model_id, "coef") for m in fitted]
    rows: list[list[object]] = []
    for key in keys:
        estimates = [own[m.model_id].get(key) for m in fitted]
        row: list[object] = [key]
        if simulated:
            truths = [e.true_value for e in estimates if e is not None and e.true_value is not None]
            row.append(truths[0] if truths else None)
        row += [e.estimate if e is not None else None for e in estimates]
        rows.append(row)
    return Block("Own-price elasticity by model", "DriversElasticity", columns, rows)


def _estimates_block(fitted: list[ModelFit], simulated: bool) -> Block:
    columns = [
        Column("Model"),
        Column("Term"),
        Column("Label"),
        Column("Group"),
        Column("Category"),
        Column("Estimate", "coef"),
        Column("Std. error", "coef"),
        Column("95% low", "coef"),
        Column("95% high", "coef"),
        Column("p-value", "pvalue"),
        Column("Effect %", "pct"),
        Column("Effect % low", "pct"),
        Column("Effect % high", "pct"),
    ]
    if simulated:
        columns += [Column("True value", "coef"), Column("Covered", "bool")]
    rows: list[list[object]] = []
    for m in fitted:
        for e in m.estimates:
            row: list[object] = [
                m.model_id,
                e.term,
                e.label,
                e.group,
                e.category,
                e.estimate,
                e.std_error,
                e.ci_low,
                e.ci_high,
                e.p_value,
                _fraction(e.effect_pct),
                _fraction(e.effect_pct_ci_low),
                _fraction(e.effect_pct_ci_high),
            ]
            if simulated:
                row += [e.true_value, _covered(e.true_value, e.ci_low, e.ci_high)]
            rows.append(row)
    return Block("Estimates (all models)", "DriversEstimates", columns, rows)


def _models_block(models: list[ModelFit], primary_id: str) -> Block:
    columns = [
        Column("Model"),
        Column("Name"),
        Column("Status"),
        Column("Primary", "bool"),
        Column("Observations", "int"),
        Column("Parameters", "int"),
        Column("Log-likelihood", "number"),
        Column("AIC", "number"),
        Column("Fit time (seconds)", "number"),
        Column("Reason"),
        Column("Method"),
    ]
    rows: list[list[object]] = [
        [
            m.model_id,
            m.name,
            m.status,
            m.model_id == primary_id,
            m.n_obs,
            m.n_params,
            m.log_likelihood,
            m.aic,
            m.fit_seconds,
            m.status_reason,
            m.method,
        ]
        for m in models
    ]
    return Block("Models", "DriversModels", columns, rows)


def drivers_sheet(bundle: ResultBundle, exported_at: datetime) -> SheetContent:
    result = bundle.drivers
    if result is None:
        return _unavailable(bundle, "Drivers")
    simulated = is_simulated(bundle) or result.is_simulated
    fitted = [m for m in result.models if m.status == "ok"]
    primary = next((m for m in result.models if m.model_id == result.primary_model_id), None)
    primary_name = (
        f"{result.primary_model_id} ({primary.name})" if primary else result.primary_model_id
    )
    content = _base(
        bundle, "Drivers", f"primary model {primary_name} · produced {moment(result.created_at)}"
    )
    content.notes = [
        *_notice_lines(result.notices),
        "Own-price elasticity e: a 1% price change moves sales by about e% (e < 0: a higher "
        "price sells less). Effect %: 100 x (exp(b) - 1), the change in sales when an event or "
        "condition is present, at the same price.",
        "All intervals are 95% confidence intervals. The primary model feeds What-if and Best "
        "prices.",
    ]
    if simulated:
        content.notes.append(
            "True value: the simulator's parameter. Covered: whether the 95% interval contains it."
        )
    content.blocks = [
        _elasticity_grid(fitted, list(bundle.summary.categories), simulated),
        _estimates_block(fitted, simulated),
        _models_block(result.models, result.primary_model_id),
    ]
    return content


# --------------------------------------------------------------------------- What-if


def _input_rows(w: WhatIfResult) -> list[tuple[str, Kind, object, object]]:
    s, b = w.inputs, w.baseline_inputs
    return [
        ("Start date", "date", s.start_date, b.start_date),
        ("Days", "int", s.days, b.days),
        ("Price", "money", s.price, b.price),
        ("List price", "money", s.original_price, b.original_price),
        ("Discount depth", "pct", s.discount_depth, b.discount_depth),
        ("Cheapest competitor price", "money", s.competitor_price, b.competitor_price),
        (
            "Competitors out of stock",
            "pct",
            s.competitor_out_of_stock_share,
            b.competitor_out_of_stock_share,
        ),
        ("Stock on hand", "units", s.stock_on_hand, b.stock_on_hand),
        ("Events", "text", ", ".join(s.events) or "none", ", ".join(b.events) or "none"),
        ("Unit cost", "money", s.unit_cost, b.unit_cost),
        ("Lowest observed price", "money", w.observed_price_range.min, w.observed_price_range.min),
        ("Highest observed price", "money", w.observed_price_range.max, w.observed_price_range.max),
    ]


def _interval_cells(interval: Interval | None, kind: Kind) -> list[Cell]:
    if interval is None:
        return [Cell(None, kind)] * 3
    return [Cell(interval.mean, kind), Cell(interval.lo, kind), Cell(interval.hi, kind)]


def _change_cells(interval: Interval | None) -> list[object]:
    if interval is None:
        return [None, None, None]
    return [_fraction(interval.mean), _fraction(interval.lo), _fraction(interval.hi)]


def _outcome_rows(
    w: WhatIfResult,
) -> list[tuple[str, Kind, Interval | None, Interval | None, Interval | None]]:
    s, b, c = w.scenario, w.baseline, w.change
    return [
        ("Demand before stock cap (units)", "units", s.demand, b.demand, None),
        ("Expected sales (units)", "units", s.expected_sales, b.expected_sales, c.sales_pct),
        ("Revenue", "money", s.revenue, b.revenue, c.revenue_pct),
        ("Profit", "money", s.profit, b.profit, c.profit_pct),
    ]


def what_if_sheet(bundle: ResultBundle, exported_at: datetime) -> SheetContent:
    if not bundle.what_ifs:
        return _unavailable(bundle, "What-if")
    n = len(bundle.what_ifs)
    stored = count(n, "stored scenario") + (", newest first" if n > 1 else "")
    content = _base(bundle, "What-if", stored)
    content.notes = [
        "Each scenario is compared with its baseline: the same product and days with the "
        "data's latest prices, competitors and stock.",
        "Low and high are 95% intervals from a parametric bootstrap over the model's estimates; "
        "Change is scenario vs. baseline in % (paired draws).",
        *_money_notes(bundle),
    ]
    input_rows: list[list[object]] = []
    outcome_rows: list[list[object]] = []
    notice_rows: list[list[object]] = []
    for number, w in enumerate(bundle.what_ifs, start=1):
        product = f"{w.product.name} ({w.product.product_id})"
        input_rows.append([number, product, "Model", w.model_id, w.model_id, False])
        for name, kind, scenario, baseline in _input_rows(w):
            input_rows.append(
                [
                    number,
                    product,
                    name,
                    Cell(scenario, kind),
                    Cell(baseline, kind),
                    scenario != baseline,
                ]
            )
        for name, kind, scenario, baseline, change in _outcome_rows(w):
            outcome_rows.append(
                [
                    number,
                    product,
                    name,
                    *_interval_cells(scenario, kind),
                    *_interval_cells(baseline, kind),
                    *_change_cells(change),
                ]
            )
        outcome_rows.append(
            [
                number,
                product,
                "Stockout probability",
                Cell(w.scenario.stockout_probability, "pct"),
                Cell(None, "pct"),
                Cell(None, "pct"),
                Cell(w.baseline.stockout_probability, "pct"),
                Cell(None, "pct"),
                Cell(None, "pct"),
                None,
                None,
                None,
            ]
        )
        notice_rows += [[number, n.level, n.message] for n in w.notices]
    value = [Column("Scenario no.", "int"), Column("Product")]
    content.blocks = [
        Block(
            "Outcomes",
            "WhatIfOutcomes",
            [
                *value,
                Column("Measure"),
                Column("Scenario"),
                Column("Scenario 95% low"),
                Column("Scenario 95% high"),
                Column("Baseline"),
                Column("Baseline 95% low"),
                Column("Baseline 95% high"),
                Column("Change", "pct"),
                Column("Change 95% low", "pct"),
                Column("Change 95% high", "pct"),
            ],
            outcome_rows,
        ),
        Block(
            "Inputs",
            "WhatIfInputs",
            [
                *value,
                Column("Input"),
                Column("Scenario"),
                Column("Baseline"),
                Column("Changed", "bool"),
            ],
            input_rows,
        ),
    ]
    if notice_rows:
        content.blocks.append(
            Block(
                "Notices",
                "WhatIfNotices",
                [Column("Scenario no.", "int"), Column("Level"), Column("Message")],
                notice_rows,
            )
        )
    return content


# --------------------------------------------------------------------------- Best prices


def _product_table(table: BestPriceTable) -> Block:
    columns = [
        Column("Product id"),
        Column("Product"),
        Column("Category"),
        Column("Current price", "money"),
        Column("Unit cost", "money"),
        Column("Recommended price", "money"),
        Column("Range low", "money"),
        Column("Range high", "money"),
        Column("Price change", "pct"),
        Column("Profit change", "pct"),
        Column("Warnings"),
    ]
    rows: list[list[object]] = [
        [
            r.product_id,
            r.name,
            r.category,
            r.current_price,
            r.unit_cost,
            r.recommended_price,
            r.range_lo,
            r.range_hi,
            _fraction(r.change_pct),
            _fraction(r.profit_change_pct),
            ", ".join(code.replace("_", " ") for code in r.warning_codes),
        ]
        for r in table.rows
    ]
    return Block("Recommendations by product", "BestPriceTable", columns, rows)


def _recommendation_block(result: BestPriceResult) -> Block:
    def money(value: float | None) -> Cell:
        return Cell(value, "money")

    def interval(item: str, values: Interval, kind: Kind, scale: float = 1.0) -> list[object]:
        return [
            item,
            Cell(values.mean * scale, kind),
            Cell(values.lo * scale, kind),
            Cell(values.hi * scale, kind),
        ]

    closed_form: Cell = (
        money(result.closed_form_price)
        if result.closed_form_price is not None
        else Cell("not defined (elasticity is not below -1)", "text")
    )
    empty = Cell(None, "text")
    rows: list[list[object]] = [
        [
            "Product",
            Cell(f"{result.product.name} ({result.product.product_id})", "text"),
            empty,
            empty,
        ],
        ["Category", Cell(result.product.category, "text"), empty, empty],
        ["Model", Cell(result.model_id, "text"), empty, empty],
        ["Start date", Cell(result.start_date, "date"), empty, empty],
        ["Days", Cell(result.days, "int"), empty, empty],
        ["Current price", money(result.current_price), empty, empty],
        ["Unit cost", money(result.unit_cost), empty, empty],
        ["Elasticity used", Cell(result.elasticity_used, "coef"), empty, empty],
        [
            "Recommended price",
            money(result.recommended_price),
            money(result.recommended_range.lo),
            money(result.recommended_range.hi),
        ],
        [
            "Change vs. current price",
            Cell(result.recommended_price / result.current_price - 1.0, "pct"),
            empty,
            empty,
        ],
        ["Closed-form price c x e / (1 + e)", closed_form, empty, empty],
        interval("Expected profit", result.expected_profit, "money"),
        interval("Current profit", result.current_profit, "money"),
        interval("Profit change", result.profit_change_pct, "pct", scale=0.01),
        ["Search range low", money(result.price_bounds.min), empty, empty],
        ["Search range high", money(result.price_bounds.max), empty, empty],
        ["Lowest observed price", money(result.observed_price_range.min), empty, empty],
        ["Highest observed price", money(result.observed_price_range.max), empty, empty],
    ]
    columns = [Column("Item"), Column("Value"), Column("95% low"), Column("95% high")]
    return Block("Single recommendation", "BestPriceSingle", columns, rows)


def _curve_block(result: BestPriceResult) -> Block:
    columns = [
        Column("Price", "money"),
        Column("Expected profit", "money"),
        Column("Profit 95% low", "money"),
        Column("Profit 95% high", "money"),
        Column("Expected units", "units"),
    ]
    rows: list[list[object]] = [
        [p.price, p.profit_mean, p.profit_lo, p.profit_hi, p.units_mean] for p in result.curve
    ]
    return Block("Profit curve", "BestPriceCurve", columns, rows)


def best_prices_sheet(bundle: ResultBundle, exported_at: datetime) -> SheetContent:
    single, table = bundle.best_price, bundle.best_price_table
    if single is None and table is None:
        return _unavailable(bundle, "Best prices")
    content = _base(bundle, "Best prices", "latest on-demand results")
    notes: list[str] = []
    notices: list[list[object]] = []
    if table is not None:
        g = table.guardrails
        notes.append(
            f"Product table: model {table.model_id}, {count(table.days, 'day')} from "
            f"{day(table.start_date)}; guardrails: at most {g.max_change_pct:g}% from the current "
            f"price and at least {g.min_margin_pct:g}% above unit cost. Range = 2.5% to 97.5% of "
            "the best price over bootstrap draws."
        )
        content.blocks.append(_product_table(table))
        notices += [["Product table", n.level, n.message] for n in table.notices]
    if single is not None:
        notes.append(
            f"Single recommendation for {single.product.name}: profit = (price - unit cost) x "
            "expected sales; the closed-form price is the optimum when the elasticity is "
            "constant. A price on a search-range bound was stopped by a guardrail."
        )
        content.blocks += [_recommendation_block(single), _curve_block(single)]
        content.charts.append(
            ChartSpec(
                block="BestPriceCurve",
                title=f"Expected profit by price: {single.product.name}",
                x_column=0,
                y_columns=(1, 2, 3),
                dashed=(2, 3),
                x_title=f"Price{_axis_unit(bundle)}",
                y_title=f"Profit{_axis_unit(bundle)}",
                kind="scatter",
            )
        )
        notices += [["Single recommendation", n.level, n.message] for n in single.notices]
    content.notes = [*notes, *_money_notes(bundle)]
    if notices:
        content.blocks.append(
            Block(
                "Notices",
                "BestPriceNotices",
                [Column("Source"), Column("Level"), Column("Message")],
                notices,
            )
        )
    return content


# --------------------------------------------------------------------------- Competitor forecast


def competitor_forecast_sheet(bundle: ResultBundle, exported_at: datetime) -> SheetContent:
    result = bundle.competitor_forecast
    if result is None or not result.available:
        content = _unavailable(bundle, "Competitor forecast")
        if result is not None:
            content.subtitle = f"{_source_line(bundle)} · produced {moment(result.created_at)}"
        return content
    config = result.config
    labels = {m.model_id: m.label for m in result.metrics}
    chosen = labels.get(result.chosen_model, result.chosen_model) if result.chosen_model else "none"
    content = _base(bundle, "Competitor forecast", f"produced {moment(result.created_at)}")
    horizon = (
        "the next week"
        if config.horizon_weeks == 1
        else f"the next {count(config.horizon_weeks, 'week')}"
    )
    origin = f"Forecast from {day(result.as_of)} for {horizon}" if result.as_of else "Forecast"
    content.notes = [
        f"{origin}; a price counts as discounted at {percent_off(config.discount_threshold)} or "
        f"more. Chosen model: {chosen}, backtested on the last "
        f"{count(config.holdout_weeks, 'week')}.",
        "P(discount): probability that the competitor discounts at least one product of the "
        "category in that week. Base rate: how often that happened before.",
        *result.notes,
        *_notice_lines(result.notices),
    ]
    forecast_rows: list[list[object]] = [
        [
            c.competitor,
            c.category,
            c.week_start,
            c.probability,
            c.base_rate,
            c.probability - c.base_rate,
            c.expected_depth,
        ]
        for c in result.forecast
    ]
    metric_rows: list[list[object]] = [
        [
            m.model_id,
            m.label,
            m.model_id == result.chosen_model,
            m.auc,
            m.brier,
            m.log_loss,
            m.n_test,
            m.positive_rate,
        ]
        for m in result.metrics
    ]
    driver_rows: list[list[object]] = [
        [e.term, e.label, e.estimate, e.std_error, e.ci_low, e.ci_high, e.p_value]
        for e in result.drivers
    ]
    calibration_rows: list[list[object]] = [
        [b.model_id, b.bin_lo, b.bin_hi, b.mean_predicted, b.observed_rate, b.n]
        for b in result.calibration
    ]
    content.blocks = [
        Block(
            "Discount forecast",
            "ForecastCells",
            [
                Column("Competitor"),
                Column("Category"),
                Column("Week start", "date"),
                Column("P(discount)", "pct"),
                Column("Base rate", "pct"),
                Column("Difference vs. base", "pct"),
                Column("Expected depth", "pct"),
            ],
            forecast_rows,
        ),
        Block(
            "Backtest metrics",
            "ForecastMetrics",
            [
                Column("Model"),
                Column("Label"),
                Column("Chosen", "bool"),
                Column("AUC", "score"),
                Column("Brier score", "score"),
                Column("Log loss", "score"),
                Column("Test cases", "int"),
                Column("Positive rate", "pct"),
            ],
            metric_rows,
        ),
        Block(
            "What drives discount depth",
            "ForecastDrivers",
            [
                Column("Term"),
                Column("Label"),
                Column("Estimate", "coef"),
                Column("Std. error", "coef"),
                Column("95% low", "coef"),
                Column("95% high", "coef"),
                Column("p-value", "pvalue"),
            ],
            driver_rows,
        ),
        Block(
            "Calibration",
            "ForecastCalibration",
            [
                Column("Model"),
                Column("Bin low", "pct"),
                Column("Bin high", "pct"),
                Column("Mean predicted", "pct"),
                Column("Observed rate", "pct"),
                Column("Cases", "int"),
            ],
            calibration_rows,
        ),
    ]
    return content


# --------------------------------------------------------------------------- Accuracy


def accuracy_sheet(bundle: ResultBundle, exported_at: datetime) -> SheetContent:
    result = bundle.accuracy
    if result is None:
        return _unavailable(bundle, "Accuracy")
    config = result.config
    content = _base(bundle, "Accuracy", f"produced {moment(result.created_at)}")
    windows = (
        f"{article(f'{config.holdout_weeks}-week')} test window"
        if config.rolling_origins == 1
        else f"{count(config.rolling_origins, 'rolling test window')} of "
        f"{count(config.holdout_weeks, 'week')} each"
    )
    content.notes = [
        f"Trained on {day_range(result.train_start, result.train_end)}; tested on "
        f"{day_range(result.test_start, result.test_end)} ({windows}). GLM: {config.glm_model}.",
        "WAPE = sum|actual - predicted| / sum actual. Bias = sum(predicted - actual) / sum actual "
        "(positive = over-forecast). Coverage: share of actual values inside the 80% / 95% "
        "prediction interval.",
        *result.notes,
        *_notice_lines(result.notices),
    ]
    metric_rows: list[list[object]] = [
        [m.model_id, m.label, m.wape, m.rmse, m.mae, m.bias, m.coverage_80, m.coverage_95, m.n_test]
        for m in result.metrics
    ]
    daily_rows: list[list[object]] = [
        [p.date, p.actual, p.seasonal_naive, p.glm, p.lightgbm] for p in result.daily_totals
    ]
    feature_rows: list[list[object]] = [
        [f.feature, f.importance]
        for f in sorted(result.feature_importance, key=lambda f: f.importance, reverse=True)
    ]
    content.blocks = [
        Block(
            "Model comparison",
            "AccuracyMetrics",
            [
                Column("Model"),
                Column("Label"),
                Column("WAPE", "pct"),
                Column("RMSE", "number"),
                Column("MAE", "number"),
                Column("Bias", "pct"),
                Column("80% coverage", "pct"),
                Column("95% coverage", "pct"),
                Column("Test points", "int"),
            ],
            metric_rows,
        ),
        Block(
            "Predicted vs. actual (daily totals)",
            "AccuracyDaily",
            [
                Column("Date", "date"),
                Column("Actual", "units"),
                Column("Seasonal naive", "units"),
                Column("GLM", "units"),
                Column("LightGBM", "units"),
            ],
            daily_rows,
        ),
        Block(
            "Feature importance (LightGBM)",
            "AccuracyFeatures",
            [Column("Feature"), Column("Share of gain", "pct")],
            feature_rows,
        ),
    ]
    content.charts.append(
        ChartSpec(
            block="AccuracyDaily",
            title="Daily total units: actual vs. forecasts",
            x_column=0,
            y_columns=(1, 2, 3, 4),
            x_title="Date",
            y_title="Units",
        )
    )
    return content


# --------------------------------------------------------------------------- Validation


def validation_sheet(bundle: ResultBundle, exported_at: datetime) -> SheetContent:
    result = bundle.validation
    if result is None:
        return _unavailable(bundle, "Validation")
    config = result.config
    content = _base(bundle, "Validation", f"produced {moment(result.created_at)}")
    content.notes = [
        *result.explanation,
        f"Monte Carlo: {count(config.n_markets, 'simulated market')} per scenario, "
        f"{count(config.n_products, 'product')} and {count(config.n_days, 'day')} each, seed "
        f"{config.seed}. A model expected to be "
        "unbiased passes with 95% coverage between 90% and 98% and a small bias; the others "
        "pass when they are visibly biased.",
        *_notice_lines(result.notices),
    ]
    check_rows: list[list[object]] = [[c.name, c.passed, c.detail] for c in result.checks]
    summary_rows: list[list[object]] = [
        [
            s.scenario,
            s.model_id,
            s.mean_abs_relative_bias,
            s.mean_coverage_95,
            s.n_runs,
            s.n_failed,
            s.expected_unbiased,
            s.passed,
        ]
        for s in result.summary
    ]
    truth_rows: list[list[object]] = [
        [
            t.parameter,
            t.label,
            t.group,
            t.true_value,
            e.model_id,
            e.estimate,
            e.ci_low,
            e.ci_high,
            e.covered,
        ]
        for t in result.single_run
        for e in t.estimates
    ]
    mc_rows: list[list[object]] = [
        [
            r.scenario,
            r.model_id,
            r.parameter,
            r.label,
            r.true_value,
            r.mean_estimate,
            r.bias,
            r.relative_bias,
            r.rmse,
            r.coverage_95,
            r.n_runs,
        ]
        for r in result.monte_carlo
    ]
    scenario_rows: list[list[object]] = [
        [
            s.key,
            s.label,
            s.description,
            "; ".join(f"{k} = {v}" for k, v in sorted(s.settings.items())),
        ]
        for s in result.scenarios
    ]
    content.blocks = [
        Block(
            "Checks",
            "ValidationChecks",
            [Column("Check"), Column("Passed", "bool"), Column("Detail")],
            check_rows,
        ),
        Block(
            "Monte Carlo summary",
            "ValidationSummary",
            [
                Column("Scenario"),
                Column("Model"),
                Column("Mean abs. relative bias", "pct"),
                Column("Mean 95% coverage", "pct"),
                Column("Runs", "int"),
                Column("Failed runs", "int"),
                Column("Expected unbiased", "bool"),
                Column("Passed", "bool"),
            ],
            summary_rows,
        ),
        Block(
            "Truth vs. estimate (this dataset)",
            "ValidationTruth",
            [
                Column("Parameter"),
                Column("Label"),
                Column("Group"),
                Column("True value", "coef"),
                Column("Model"),
                Column("Estimate", "coef"),
                Column("95% low", "coef"),
                Column("95% high", "coef"),
                Column("Covered", "bool"),
            ],
            truth_rows,
        ),
        Block(
            "Monte Carlo by parameter",
            "ValidationMonteCarlo",
            [
                Column("Scenario"),
                Column("Model"),
                Column("Parameter"),
                Column("Label"),
                Column("True value", "coef"),
                Column("Mean estimate", "coef"),
                Column("Bias", "coef"),
                Column("Relative bias", "pct"),
                Column("RMSE", "coef"),
                Column("95% coverage", "pct"),
                Column("Runs", "int"),
            ],
            mc_rows,
        ),
        Block(
            "Scenarios",
            "ValidationScenarios",
            [Column("Scenario"), Column("Label"), Column("Description"), Column("Settings")],
            scenario_rows,
        ),
    ]
    return content


SHEET_BUILDERS: dict[str, SheetBuilder] = {
    "Summary": summary_sheet,
    "Drivers": drivers_sheet,
    "What-if": what_if_sheet,
    "Best prices": best_prices_sheet,
    "Competitor forecast": competitor_forecast_sheet,
    "Accuracy": accuracy_sheet,
    "Validation": validation_sheet,
}
