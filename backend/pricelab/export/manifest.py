"""Which sheets the workbook has, whether each has content, and how to produce a missing one."""

from __future__ import annotations

import re

from pricelab.schema import ExportManifest, ExportSheet, ResultBundle

SHEET_NAMES = (
    "Summary",
    "Drivers",
    "What-if",
    "Best prices",
    "Competitor forecast",
    "Accuracy",
    "Validation",
)
"""Sheet order in the workbook. Excel allows at most 31 characters per sheet name."""


def is_simulated(bundle: ResultBundle) -> bool:
    return bundle.summary.source == "simulated"


def missing_reason(sheet: str, bundle: ResultBundle) -> str | None:
    """Why the sheet has no content (None: it has content). Phrased as what to do next."""
    no_drivers = bundle.drivers is None
    if sheet == "Summary":
        return None
    if sheet == "Drivers":
        return "Run Drivers on the Drivers page first." if no_drivers else None
    if sheet == "What-if":
        if bundle.what_ifs:
            return None
        if no_drivers:
            return "Run Drivers first, then try a scenario on the What-if page."
        return "Try a scenario on the What-if page first."
    if sheet == "Best prices":
        if bundle.best_price is not None or bundle.best_price_table is not None:
            return None
        if no_drivers:
            return "Run Drivers first, then compute a best price on the Best price page."
        return "Compute a best price on the Best price page first."
    if sheet == "Competitor forecast":
        forecast = bundle.competitor_forecast
        if forecast is None:
            return "Run Competitor forecast on the Competitor forecast page first."
        if not forecast.available:
            return forecast.unavailable_reason or "No competitor data in this dataset."
        return None
    if sheet == "Accuracy":
        return "Run Accuracy on the Accuracy page first." if bundle.accuracy is None else None
    if sheet == "Validation":
        if bundle.validation is not None:
            return None
        if not is_simulated(bundle):
            return (
                "Validation needs simulated data: true parameters are known only for the "
                "market simulator."
            )
        return "Run Validation on the Validation page first."
    raise ValueError(f"unknown sheet {sheet!r}")


def export_filename(bundle: ResultBundle) -> str:
    """`pricelab-<dataset name as a slug>.xlsx`, ASCII only (safe in a download header)."""
    slug = re.sub(r"[^a-z0-9]+", "-", bundle.summary.name.lower()).strip("-")[:60].strip("-")
    return f"pricelab-{slug or bundle.summary.id}.xlsx"


def build_manifest(bundle: ResultBundle) -> ExportManifest:
    sheets = []
    for name in SHEET_NAMES:
        reason = missing_reason(name, bundle)
        sheets.append(ExportSheet(name=name, available=reason is None, reason=reason))
    return ExportManifest(
        dataset_id=bundle.summary.id, filename=export_filename(bundle), sheets=sheets
    )
