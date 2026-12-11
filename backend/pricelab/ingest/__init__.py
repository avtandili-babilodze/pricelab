"""File upload, column mapping, data validation and sample datasets (PLAN 5.1, 5.3).

Owner: track 3.

Pipeline of an upload (each step in its own module):

    files.py      save the upload; read CSV (encoding + delimiter sniffing) / XLSX / XLS raw
    mapping.py    guess which uploaded column is which schema column
    parsing.py    parse raw cells into dates, numbers, booleans and strings
    cleaning.py   per-table rules and their automatic fixes (duplicates, bad prices, ...)
    timeline.py   frequency detection, date gaps, short histories, mixed frequency
    importer.py   the whole pipeline, the validation report and the final `Dataset`

Samples: `samples.py` (registry, loading) and `freshretailnet.py` (download, sample selection
and the adapter from FreshRetailNet-50K's columns to ours).
"""

from __future__ import annotations

from pathlib import Path

from pricelab.ingest import files, importer, samples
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

__all__ = [
    "build_dataset",
    "list_samples",
    "load_sample",
    "preview_upload",
    "save_upload",
    "table_infos",
    "validate_import",
]


def table_infos() -> list[TableInfo]:
    """The target schema of every table, for the column-mapping screen."""
    return importer.table_infos()


def save_upload(uploads_dir: Path, filename: str, content: bytes) -> str:
    """Store an uploaded file under `uploads_dir` and return its new file id.

    The name is sanitised, the type must be CSV/TXT/TSV/XLSX/XLSM/XLS, and files that are empty
    or larger than `files.MAX_UPLOAD_BYTES` (100 MB) raise `InvalidInput`.
    """
    return files.save_upload(uploads_dir, filename, content)


def preview_upload(
    uploads_dir: Path, file_id: str, table: TableName, sheet: str | None = None
) -> ImportFilePreview:
    """Read a stored upload (CSV, XLSX or XLS), and guess its column mapping for `table`.

    Raises `NotFound` for an unknown file id and `InvalidInput` for an unreadable file or an
    unknown sheet.
    """
    return importer.preview_upload(uploads_dir, file_id, table, sheet)


def validate_import(uploads_dir: Path, request: ImportRequest) -> ValidationReport:
    """Apply the column mappings and build the data-quality report (nothing is saved).

    Raises `NotFound` for an unknown file id and `InvalidInput` when a mapping names a column
    that is not in the file or a target that is not in the table.
    """
    return importer.validate_import(uploads_dir, request)


def build_dataset(uploads_dir: Path, request: ImportRequest, *, dataset_id: str) -> Dataset:
    """Build a `Dataset` (source="upload") from mapped uploads.

    Raises `pricelab.errors.ValidationFailed` when the report has errors. Missing optional
    tables degrade gracefully: no products table gives one category 'all'; no calendar gives
    the built-in Georgian calendar.
    """
    return importer.build_dataset(uploads_dir, request, dataset_id=dataset_id)


def list_samples(data_dir: Path) -> list[SampleInfo]:
    """The sample real datasets and whether each one is available locally."""
    return samples.list_samples(data_dir)


def load_sample(
    data_dir: Path, sample_id: str, *, dataset_id: str, progress: ProgressFn = noop_progress
) -> Dataset:
    """Load (downloading if needed and allowed) a sample and adapt it to our schema."""
    return samples.load_sample(data_dir, sample_id, dataset_id=dataset_id, progress=progress)
