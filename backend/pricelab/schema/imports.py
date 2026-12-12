"""Uploading files, mapping their columns to our schema, and the data-validation report."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import Field

from pricelab.schema.common import ApiModel, Frequency, TableName
from pricelab.schema.tables import Capabilities, ColumnKind

CellValue = str | float | int | bool | None


class ColumnInfo(ApiModel):
    name: str
    kind: ColumnKind
    required: bool
    description: str


class TableInfo(ApiModel):
    """The target schema of one table, for the column-mapping screen."""

    name: TableName
    required: bool
    description: str
    columns: list[ColumnInfo]


class ColumnMappingEntry(ApiModel):
    """One target column and the uploaded column guessed for it."""

    target: str = Field(description="Our schema column, e.g. 'units_sold'.")
    source: str | None = Field(description="The uploaded column mapped to it, or null.")
    required: bool
    confidence: float = Field(ge=0, le=1, description="How sure the automatic guess is.")


class ImportFilePreview(ApiModel):
    """What the server read from an uploaded file, plus its guessed column mapping."""

    file_id: str
    filename: str
    table: TableName
    sheets: list[str] = Field(description="Sheet names for Excel files; empty for CSV.")
    sheet: str | None = Field(description="The sheet that was read.")
    columns: list[str]
    n_rows: int
    preview_rows: list[dict[str, CellValue]] = Field(description="The first rows (at most 20).")
    mapping: list[ColumnMappingEntry]


class ImportTable(ApiModel):
    """One uploaded file and how its columns map to a table of our schema."""

    file_id: str
    table: TableName
    sheet: str | None = None
    mapping: dict[str, str | None] = Field(
        description="Target column -> uploaded column (null leaves an optional column empty)."
    )


class ImportRequest(ApiModel):
    name: str = Field(min_length=1, max_length=80, description="Name for the new dataset.")
    tables: list[ImportTable] = Field(min_length=1)
    currency: str | None = Field(
        "GEL",
        pattern=r"^[A-Z]{3}$",
        description="ISO 4217 code of the uploaded prices and costs; null = unknown (money "
        "values are then shown without a currency sign).",
    )


IssueCode = Literal[
    "unmapped_required",
    "unparseable_values",
    "missing_values",
    "negative_values",
    "non_positive_price",
    "price_above_original",
    "duplicate_rows",
    "date_gaps",
    "too_little_data",
    "unknown_products",
    "mixed_frequency",
    "other",
]


class ValidationIssue(ApiModel):
    severity: Literal["error", "warning", "info"]
    code: IssueCode
    table: TableName
    column: str | None = None
    count: int = Field(ge=0, description="How many rows (or products) are affected.")
    message: str
    examples: list[str] = Field(default_factory=list, description="A few affected values or rows.")


class ValidationReport(ApiModel):
    """Data-quality report. `ok` is false when any issue has severity 'error'."""

    ok: bool
    frequency: Frequency
    n_rows: dict[str, int] = Field(description="Row count per table that was provided.")
    date_start: date | None
    date_end: date | None
    n_products: int
    issues: list[ValidationIssue]
    capabilities: Capabilities
    degraded: list[str] = Field(
        description="Plain sentences on what is switched off, e.g. 'No competitor data: "
        "competitor terms are dropped from the models.'"
    )
