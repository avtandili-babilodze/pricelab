"""The Excel export, read back with openpyxl: sheets, headers, values, formats and the manifest."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from io import BytesIO
from typing import Any
from zipfile import ZipFile

import pytest
from openpyxl import load_workbook
from openpyxl.workbook.workbook import Workbook
from openpyxl.worksheet.worksheet import Worksheet

from pricelab.export import build_workbook, export_manifest
from pricelab.export.layout import NUMBER_FORMATS, SIMULATED_BANNER, money_format
from pricelab.export.manifest import SHEET_NAMES
from pricelab.export.workbook import workbook_bytes
from pricelab.schema import ResultBundle
from tests.explain.example_bundles import empty_bundle, full_bundle

EXPORTED_AT = datetime(2026, 1, 2, 3, 4, tzinfo=UTC)


def read(bundle: ResultBundle) -> Workbook:
    return load_workbook(BytesIO(workbook_bytes(bundle, exported_at=EXPORTED_AT)))


def table_rows(ws: Worksheet, name: str) -> list[dict[str, Any]]:
    """The rows of one Excel table as dicts keyed by header."""
    cells = list(ws[ws.tables[name].ref])
    headers = [c.value for c in cells[0]]
    return [dict(zip(headers, row, strict=True)) for row in (list(r) for r in cells[1:])]


def values(rows: list[dict[str, Any]], column: str) -> list[Any]:
    return [r[column].value for r in rows]


@pytest.fixture(scope="module")
def full() -> Workbook:
    return read(full_bundle())


@pytest.fixture(scope="module")
def empty_real() -> Workbook:
    return read(empty_bundle(source="upload"))


# --------------------------------------------------------------------------- structure


def test_build_workbook_returns_a_valid_xlsx() -> None:
    data = build_workbook(full_bundle())
    assert data[:2] == b"PK"  # a zip container
    assert load_workbook(BytesIO(data)).sheetnames == list(SHEET_NAMES)


def test_sheet_names_and_order(full: Workbook) -> None:
    assert full.sheetnames == list(SHEET_NAMES)
    assert all(len(name) <= 31 for name in full.sheetnames)


def test_every_data_sheet_has_tables_and_a_frozen_header(full: Workbook) -> None:
    expected = {
        "Summary": {"SummaryDataset", "SummaryContents"},
        "Drivers": {"DriversElasticity", "DriversEstimates", "DriversModels"},
        "What-if": {"WhatIfOutcomes", "WhatIfInputs", "WhatIfNotices"},
        "Best prices": {"BestPriceTable", "BestPriceSingle", "BestPriceCurve", "BestPriceNotices"},
        "Competitor forecast": {
            "ForecastCells",
            "ForecastMetrics",
            "ForecastDrivers",
            "ForecastCalibration",
        },
        "Accuracy": {"AccuracyMetrics", "AccuracyDaily", "AccuracyFeatures"},
        "Validation": {
            "ValidationChecks",
            "ValidationSummary",
            "ValidationTruth",
            "ValidationMonteCarlo",
            "ValidationScenarios",
        },
    }
    for name, tables in expected.items():
        ws = full[name]
        assert set(ws.tables) == tables, name
        # The pane is frozen right below the header row of the tables.
        first_table = ws.tables[sorted(tables)[0]]
        header_row = int("".join(ch for ch in first_table.ref.split(":")[0] if ch.isdigit()))
        assert ws.freeze_panes == f"A{header_row + 1}", name
        for table in ws.tables.values():
            header = next(iter(ws[table.ref]))
            names = [c.value for c in header]
            assert all(isinstance(n, str) and n for n in names)
            assert len({n.lower() for n in names}) == len(names), "table headers must be unique"
            assert all(c.font.bold for c in header)


def test_no_nan_or_infinity_anywhere(full: Workbook) -> None:
    for ws in full.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                if isinstance(cell.value, float):
                    assert math.isfinite(cell.value), f"{ws.title}!{cell.coordinate}"
                if isinstance(cell.value, str):
                    assert cell.value.lower() not in {"nan", "inf", "-inf"}


def test_column_widths_are_set(full: Workbook) -> None:
    ws = full["Drivers"]
    widths = [ws.column_dimensions[letter].width for letter in "ABCDEFG"]
    assert all(8 <= w <= 60 for w in widths)


def test_charts_for_the_profit_curve_and_forecast_vs_actual(full: Workbook) -> None:
    # openpyxl keeps charts it wrote; on reading back they are dropped, so check the bytes.
    data = workbook_bytes(full_bundle(), exported_at=EXPORTED_AT)
    names = ZipFile(BytesIO(data)).namelist()
    assert len([n for n in names if n.startswith("xl/charts/chart")]) == 2


# --------------------------------------------------------------------------- Summary


def test_summary_states_simulated_data_and_dataset_facts(full: Workbook) -> None:
    ws = full["Summary"]
    texts = [c.value for c in ws["A"] if isinstance(c.value, str)]
    assert SIMULATED_BANNER in texts
    facts = {r["Item"].value: r["Value"] for r in table_rows(ws, "SummaryDataset")}
    assert facts["Data source"].value == "Simulated market"
    assert facts["Products"].value == 200
    assert facts["Products"].number_format == NUMBER_FORMATS["int"]
    assert facts["First date"].value == datetime(2024, 1, 1)
    assert facts["Workbook exported (UTC)"].value == datetime(2026, 1, 2, 3, 4)
    contents = {r["Sheet"].value: r for r in table_rows(ws, "SummaryContents")}
    assert set(contents) == set(SHEET_NAMES)
    assert contents["Drivers"]["Produced (UTC)"].value == datetime(2026, 12, 12, 9, 50)
    assert all(r["Available"].value == "yes" for r in contents.values())


def test_real_data_has_no_simulated_banner_and_no_truth_columns() -> None:
    wb = read(full_bundle(source="upload"))
    for ws in wb.worksheets:
        assert SIMULATED_BANNER not in [c.value for c in ws["A"]]
    drivers = wb["Drivers"]
    headers = [c.value for c in next(iter(drivers[drivers.tables["DriversEstimates"].ref]))]
    assert "True value" not in headers
    assert "Covered" not in headers


# --------------------------------------------------------------------------- Drivers


def test_drivers_estimates_with_intervals_and_truth(full: Workbook) -> None:
    bundle = full_bundle()
    assert bundle.drivers is not None
    ws = full["Drivers"]
    rows = table_rows(ws, "DriversEstimates")
    n_estimates = sum(len(m.estimates) for m in bundle.drivers.models if m.status == "ok")
    assert len(rows) == n_estimates

    m2 = next(m for m in bundle.drivers.models if m.model_id == "M2")
    tvs = next(e for e in m2.estimates if e.term == "elasticity:TVs")
    row = next(r for r in rows if r["Model"].value == "M2" and r["Term"].value == "elasticity:TVs")
    assert row["Estimate"].value == pytest.approx(tvs.estimate)
    assert row["95% low"].value == pytest.approx(tvs.ci_low)
    assert row["95% high"].value == pytest.approx(tvs.ci_high)
    assert row["True value"].value == pytest.approx(tvs.true_value)
    assert row["Estimate"].number_format == "0.000"
    assert row["Covered"].value == (
        "yes" if tvs.ci_low <= tvs.true_value <= tvs.ci_high else "no"  # type: ignore[operator]
    )
    event = next(
        r for r in rows if r["Term"].value == "event:black_friday" and r["Model"].value == "M2"
    )
    est = next(e for e in m2.estimates if e.term == "event:black_friday")
    assert est.effect_pct is not None
    assert event["Effect %"].value == pytest.approx(est.effect_pct / 100)  # stored as a fraction
    assert event["Effect %"].number_format == "0.0%"


def test_drivers_elasticity_grid(full: Workbook) -> None:
    rows = table_rows(full["Drivers"], "DriversElasticity")
    assert [r["Category"].value for r in rows][:6] == full_bundle().summary.categories
    pooled = rows[-1]
    assert pooled["Category"].value == "All products (pooled)"
    assert pooled["M0"].value == pytest.approx(-0.42)
    assert rows[0]["True value"].value == pytest.approx(-2.2)


# --------------------------------------------------------------------------- What-if


def test_what_if_outcomes_and_inputs(full: Workbook) -> None:
    w = full_bundle().what_ifs[0]
    ws = full["What-if"]
    outcomes = {r["Measure"].value: r for r in table_rows(ws, "WhatIfOutcomes")}
    revenue = outcomes["Revenue"]
    assert revenue["Scenario"].value == pytest.approx(w.scenario.revenue.mean)
    assert revenue["Scenario 95% low"].value == pytest.approx(w.scenario.revenue.lo)
    assert revenue["Baseline 95% high"].value == pytest.approx(w.baseline.revenue.hi)
    assert revenue["Scenario"].number_format == '"₾"#,##0.00'
    assert revenue["Change"].value == pytest.approx(w.change.revenue_pct.mean / 100)
    assert outcomes["Stockout probability"]["Scenario"].number_format == "0.0%"

    inputs = {r["Input"].value: r for r in table_rows(ws, "WhatIfInputs")}
    assert inputs["Price"]["Scenario"].value == pytest.approx(w.inputs.price)
    assert inputs["Price"]["Baseline"].value == pytest.approx(w.baseline_inputs.price)
    assert inputs["Price"]["Changed"].value == "yes"
    assert inputs["Events"]["Changed"].value == "no"
    assert inputs["Discount depth"]["Scenario"].number_format == "0.0%"


# --------------------------------------------------------------------------- Best prices


def test_best_prices_single_and_table(full: Workbook) -> None:
    bundle = full_bundle()
    assert bundle.best_price is not None
    assert bundle.best_price_table is not None
    ws = full["Best prices"]
    table = table_rows(ws, "BestPriceTable")
    assert len(table) == len(bundle.best_price_table.rows)
    first = bundle.best_price_table.rows[0]
    assert table[0]["Recommended price"].value == pytest.approx(first.recommended_price)
    assert table[0]["Current price"].number_format == '"₾"#,##0.00'
    assert table[0]["Price change"].value == pytest.approx(first.change_pct / 100)  # type: ignore[operator]

    single = {r["Item"].value: r for r in table_rows(ws, "BestPriceSingle")}
    rec = single["Recommended price"]
    assert rec["Value"].value == pytest.approx(bundle.best_price.recommended_price)
    assert rec["95% low"].value == pytest.approx(bundle.best_price.recommended_range.lo)
    assert rec["95% high"].value == pytest.approx(bundle.best_price.recommended_range.hi)
    assert single["Elasticity used"]["Value"].number_format == "0.000"
    curve = table_rows(ws, "BestPriceCurve")
    assert len(curve) == len(bundle.best_price.curve)


# ------------------------------------------------------------ forecast, accuracy, validation


def test_competitor_forecast_sheet(full: Workbook) -> None:
    result = full_bundle().competitor_forecast
    assert result is not None
    ws = full["Competitor forecast"]
    cells = table_rows(ws, "ForecastCells")
    assert len(cells) == len(result.forecast)
    assert cells[0]["P(discount)"].value == pytest.approx(result.forecast[0].probability)
    assert cells[0]["P(discount)"].number_format == "0.0%"
    assert cells[0]["Week start"].value == datetime.combine(
        result.forecast[0].week_start, datetime.min.time()
    )
    metrics = {r["Model"].value: r for r in table_rows(ws, "ForecastMetrics")}
    assert metrics[result.chosen_model]["Chosen"].value == "yes"
    assert metrics["base_rate"]["AUC"].number_format == "0.000"


def test_accuracy_sheet(full: Workbook) -> None:
    result = full_bundle().accuracy
    assert result is not None
    ws = full["Accuracy"]
    metrics = {r["Model"].value: r for r in table_rows(ws, "AccuracyMetrics")}
    glm = next(m for m in result.metrics if m.model_id == "glm")
    assert metrics["glm"]["WAPE"].value == pytest.approx(glm.wape)
    assert metrics["glm"]["WAPE"].number_format == "0.0%"
    assert metrics["seasonal_naive"]["95% coverage"].value is None  # no interval: empty, not NaN
    daily = table_rows(ws, "AccuracyDaily")
    assert len(daily) == len(result.daily_totals)
    assert daily[0]["Date"].value == datetime(2025, 11, 5)
    assert daily[0]["Date"].number_format == "d mmm yyyy"


def test_validation_sheet(full: Workbook) -> None:
    result = full_bundle().validation
    assert result is not None
    ws = full["Validation"]
    checks = table_rows(ws, "ValidationChecks")
    assert values(checks, "Check") == [c.name for c in result.checks]
    truth = table_rows(ws, "ValidationTruth")
    assert len(truth) == sum(len(t.estimates) for t in result.single_run)
    mc = table_rows(ws, "ValidationMonteCarlo")
    assert len(mc) == len(result.monte_carlo)
    assert mc[0]["Bias"].value == pytest.approx(result.monte_carlo[0].bias)
    assert mc[0]["95% coverage"].number_format == "0.0%"
    texts = [c.value for c in ws["A"] if isinstance(c.value, str)]
    assert result.explanation[0] in texts


# ------------------------------------------------------------ missing results and manifest


def test_mostly_missing_workbook_explains_how_to_fill_each_sheet(empty_real: Workbook) -> None:
    manifest = export_manifest(empty_bundle(source="upload"))
    assert empty_real.sheetnames == list(SHEET_NAMES)
    for sheet in manifest.sheets:
        ws = empty_real[sheet.name]
        if sheet.name == "Summary":
            assert sheet.available
            continue
        assert not sheet.available
        assert sheet.reason
        texts = [c.value for c in ws["A"] if isinstance(c.value, str)]
        assert f"Not available: {sheet.reason}" in texts
        assert not ws.tables


def test_manifest_with_everything() -> None:
    manifest = export_manifest(full_bundle())
    assert manifest.dataset_id == "a1b2c3d4e5f6"
    assert manifest.filename == "pricelab-simulated-market-seed-42.xlsx"
    assert [s.name for s in manifest.sheets] == list(SHEET_NAMES)
    assert all(s.available and s.reason is None for s in manifest.sheets)


def test_manifest_reasons() -> None:
    simulated = {s.name: s.reason for s in export_manifest(empty_bundle()).sheets}
    real = {s.name: s.reason for s in export_manifest(empty_bundle(source="upload")).sheets}
    assert simulated["Summary"] is None
    assert simulated["Validation"] == "Run Validation on the Validation page first."
    assert real["Validation"] is not None
    assert "simulated data" in real["Validation"]
    assert simulated["What-if"] == "Run Drivers first, then try a scenario on the What-if page."

    with_drivers = full_bundle()
    with_drivers.what_ifs = []
    with_drivers.best_price = None
    with_drivers.best_price_table = None
    reasons = {s.name: s.reason for s in export_manifest(with_drivers).sheets}
    assert reasons["What-if"] == "Try a scenario on the What-if page first."
    assert reasons["Best prices"] == "Compute a best price on the Best price page first."


def test_manifest_and_sheet_when_there_is_no_competitor_data() -> None:
    bundle = full_bundle()
    assert bundle.competitor_forecast is not None
    bundle.competitor_forecast = bundle.competitor_forecast.model_copy(
        update={"available": False, "unavailable_reason": "No competitor data in this dataset."}
    )
    sheet = next(s for s in export_manifest(bundle).sheets if s.name == "Competitor forecast")
    assert sheet.available is False
    assert sheet.reason == "No competitor data in this dataset."
    ws = read(bundle)["Competitor forecast"]
    assert "Not available: No competitor data in this dataset." in [c.value for c in ws["A"]]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Simulated market (seed 42)", "pricelab-simulated-market-seed-42.xlsx"),
        ("  Sales 2025 / Q4!! ", "pricelab-sales-2025-q4.xlsx"),
        ("გაყიდვები", "pricelab-a1b2c3d4e5f6.xlsx"),  # no ASCII letters: fall back to the id
    ],
)
def test_filename_slug(name: str, expected: str) -> None:
    bundle = empty_bundle()
    bundle.summary = bundle.summary.model_copy(update={"name": name})
    assert export_manifest(bundle).filename == expected


def test_dates_are_written_as_excel_dates(full: Workbook) -> None:
    ws = full["What-if"]
    start = next(r for r in table_rows(ws, "WhatIfInputs") if r["Input"].value == "Start date")
    assert start["Scenario"].value == datetime(2025, 12, 31)
    assert start["Scenario"].number_format == "d mmm yyyy"


# --------------------------------------------------------------------------- readable text


def _texts(ws: Worksheet) -> list[str]:
    return [c.value for c in ws["A"] if isinstance(c.value, str)]


def test_sheet_text_reads_well(full: Workbook) -> None:
    """Dates as "5 Nov 2025", counts with their nouns, no "(s)" plurals and no ISO dates."""
    summary = full["Summary"]
    assert summary["A2"].value.endswith("exported 2 Jan 2026, 03:04 UTC")
    facts = {r["Item"].value: r["Value"] for r in table_rows(summary, "SummaryDataset")}
    assert facts["Prices in"].value == "GEL (₾)"
    for ws in full.worksheets:
        for text in _texts(ws):
            assert "(s)" not in text, text
            assert not any(f"{year}-" in text for year in ("2024", "2025", "2026")), text
    accuracy = _texts(full["Accuracy"])
    assert any(t.startswith("Trained on ") and " test window" in t for t in accuracy)
    what_if = full["What-if"]["A2"].value
    n = len(full_bundle().what_ifs)
    assert ("1 stored scenario" if n == 1 else f"{n} stored scenarios, newest first") in what_if


def test_money_cells_carry_the_dataset_unit() -> None:
    assert money_format("currency", "GEL") == '"₾"#,##0.00'
    assert money_format("currency", "CHF") == '#,##0.00" CHF"'
    assert money_format("currency", None) == NUMBER_FORMATS["money"]
    assert money_format("share_of_list_price", None) == NUMBER_FORMATS["money"]

    bundle = full_bundle(source="sample")
    bundle.summary = bundle.summary.model_copy(
        update={"price_unit": "share_of_list_price", "currency": None}
    )
    wb = read(bundle)
    ws = wb["Best prices"]
    table = table_rows(ws, "BestPriceTable")
    assert table[0]["Current price"].number_format == "#,##0.00"
    assert any("shares of each product's list price" in t for t in _texts(ws))
    facts = {r["Item"].value: r["Value"] for r in table_rows(wb["Summary"], "SummaryDataset")}
    assert facts["Prices in"].value.startswith("Share of each product's list price")
    chart = ws._charts[0]
    assert "share of list price" in str(chart.x_axis.title.tx.rich.p[0].r[0].t)


def test_accuracy_note_names_one_window_with_its_article() -> None:
    bundle = full_bundle()
    assert bundle.accuracy is not None
    config = bundle.accuracy.config.model_copy(update={"holdout_weeks": 8, "rolling_origins": 1})
    bundle.accuracy = bundle.accuracy.model_copy(update={"config": config})
    texts = _texts(read(bundle)["Accuracy"])
    assert any("(an 8-week test window)" in t for t in texts)
