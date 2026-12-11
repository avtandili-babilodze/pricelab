"""Excel export of every available result (PLAN section 8, screen 9). Owner: track 4.

Internals:
- `manifest`: sheet names, availability and the "how to produce it" reasons, the file name;
- `sheets`: what each of the seven sheets contains, built from the `ResultBundle`;
- `layout`: how a sheet is written (title, notes, Excel tables, number formats, charts);
- `workbook`: assembling the sheets into one `.xlsx` file.
"""

from __future__ import annotations

from pricelab.export.manifest import build_manifest
from pricelab.export.workbook import workbook_bytes
from pricelab.schema import ExportManifest, ResultBundle

__all__ = ["build_workbook", "export_manifest"]


def export_manifest(bundle: ResultBundle) -> ExportManifest:
    """Which sheets the workbook will contain, and why any are empty."""
    return build_manifest(bundle)


def build_workbook(bundle: ResultBundle) -> bytes:
    """The .xlsx workbook as bytes."""
    return workbook_bytes(bundle)
