"""Assemble the workbook: one sheet per builder, in `SHEET_NAMES` order, saved to bytes."""

from __future__ import annotations

from datetime import UTC, datetime
from io import BytesIO

from openpyxl import Workbook

from pricelab.export.layout import write_sheet
from pricelab.export.manifest import SHEET_NAMES
from pricelab.export.sheets import SHEET_BUILDERS
from pricelab.schema import ResultBundle


def render_workbook(bundle: ResultBundle, *, exported_at: datetime | None = None) -> Workbook:
    """The workbook object (tests and callers that want to inspect it before saving)."""
    moment = exported_at or datetime.now(UTC)
    workbook = Workbook()
    workbook.remove(workbook.active)  # type: ignore[arg-type]  # start without the default sheet
    workbook.properties.creator = "PriceLab"
    workbook.properties.title = f"PriceLab export: {bundle.summary.name}"
    for name in SHEET_NAMES:
        content = SHEET_BUILDERS[name](bundle, moment)
        write_sheet(workbook.create_sheet(), content)
    workbook.active = 0
    return workbook


def workbook_bytes(bundle: ResultBundle, *, exported_at: datetime | None = None) -> bytes:
    buffer = BytesIO()
    render_workbook(bundle, exported_at=exported_at).save(buffer)
    return buffer.getvalue()
