"""Excel export of every available result (PLAN section 8, screen 9). Owner: track 4."""

from __future__ import annotations

from pricelab.schema import ExportManifest, ResultBundle


def export_manifest(bundle: ResultBundle) -> ExportManifest:
    """Which sheets the workbook will contain, and why any are empty."""
    raise NotImplementedError("track 4")


def build_workbook(bundle: ResultBundle) -> bytes:
    """The .xlsx workbook as bytes."""
    raise NotImplementedError("track 4")
