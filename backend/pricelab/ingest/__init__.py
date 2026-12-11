"""File upload, column mapping, data validation and sample datasets (PLAN 5.1, 5.3).

Owner: track 3.
"""

from __future__ import annotations

from pathlib import Path

from pricelab.progress import ProgressFn, noop_progress
from pricelab.schema import (
    Dataset,
    ImportFilePreview,
    ImportRequest,
    SampleInfo,
    TableInfo,
    TableName,
    ValidationReport,
)


def table_infos() -> list[TableInfo]:
    """The target schema of every table, for the column-mapping screen."""
    raise NotImplementedError("track 3")


def save_upload(uploads_dir: Path, filename: str, content: bytes) -> str:
    """Store an uploaded file under `uploads_dir` and return its new file id."""
    raise NotImplementedError("track 3")


def preview_upload(
    uploads_dir: Path, file_id: str, table: TableName, sheet: str | None = None
) -> ImportFilePreview:
    """Read a stored upload (CSV, XLSX or XLS), and guess its column mapping for `table`."""
    raise NotImplementedError("track 3")


def validate_import(uploads_dir: Path, request: ImportRequest) -> ValidationReport:
    """Apply the column mappings and build the data-quality report (nothing is saved)."""
    raise NotImplementedError("track 3")


def build_dataset(uploads_dir: Path, request: ImportRequest, *, dataset_id: str) -> Dataset:
    """Build a `Dataset` (source="upload") from mapped uploads.

    Raises `pricelab.errors.ValidationFailed` when the report has errors. Missing optional
    tables degrade gracefully: no products table gives one category 'all'; no calendar gives
    the built-in Georgian calendar.
    """
    raise NotImplementedError("track 3")


def list_samples(data_dir: Path) -> list[SampleInfo]:
    """The sample real datasets and whether each one is available locally."""
    raise NotImplementedError("track 3")


def load_sample(
    data_dir: Path, sample_id: str, *, dataset_id: str, progress: ProgressFn = noop_progress
) -> Dataset:
    """Load (downloading if needed and allowed) a sample and adapt it to our schema."""
    raise NotImplementedError("track 3")
