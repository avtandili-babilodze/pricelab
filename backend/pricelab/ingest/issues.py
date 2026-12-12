"""Collecting data-quality issues while cleaning, plus small helpers for readable messages.

Message text uses the shared helpers in `pricelab.text` ("1 row has", "3 rows have",
"11,200 product-days", "6 Jan 2025").

Severity policy (the same everywhere in the importer):

- **error**: the data cannot be used as it is (a required column is unmapped or unreadable,
  nothing is left after cleaning). The import is blocked until the user fixes it.
- **warning**: something is wrong or suspicious. The message says which automatic fix was
  applied, or, when no safe fix exists (date gaps, a suspicious unit), that nothing was changed
  and what the user can do.
- **info**: worth knowing, nothing was changed (for example products with little history).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from pricelab.schema import IssueCode, TableName, ValidationIssue
from pricelab.text import day

Severity = Literal["error", "warning", "info"]

MAX_EXAMPLES = 5


@dataclass
class IssueLog:
    issues: list[ValidationIssue] = field(default_factory=list)

    def add(
        self,
        severity: Severity,
        code: IssueCode,
        table: TableName,
        message: str,
        *,
        count: int = 0,
        column: str | None = None,
        examples: Iterable[object] = (),
    ) -> None:
        self.issues.append(
            ValidationIssue(
                severity=severity,
                code=code,
                table=table,
                column=column,
                count=max(int(count), 0),
                message=message,
                examples=[str(e) for e in list(examples)[:MAX_EXAMPLES]],
            )
        )

    @property
    def has_errors(self) -> bool:
        return any(issue.severity == "error" for issue in self.issues)

    def errors(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    def warnings(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.severity == "warning"]


def it_is(n: int) -> str:
    """The pronoun and verb for n rows or products: "it is" for 1, "they are" otherwise."""
    return "it is" if n == 1 else "they are"


def format_value(value: object) -> str:
    """A cell for a message: dates as "6 Jan 2025", numbers with thousands separators and at
    most 4 decimals ("1,449.99", "0.8")."""
    if (
        value is None
        or value is pd.NaT
        or (isinstance(value, float | np.floating) and value != value)
    ):
        return "(blank)"
    if isinstance(value, pd.Timestamp | dt.date):
        return day(value)
    if isinstance(value, float | np.floating):
        return f"{float(value):,.4f}".rstrip("0").rstrip(".")
    if isinstance(value, int | np.integer) and not isinstance(value, bool | np.bool_):
        return f"{int(value):,}"
    return str(value)


def row_examples(frame: pd.DataFrame, mask: pd.Series, columns: tuple[str, ...]) -> list[str]:
    """A few affected rows as 'value / value', e.g. '6 Jan 2025 / TV-55 / 3'."""
    rows = frame.loc[mask, [c for c in columns if c in frame.columns]].head(MAX_EXAMPLES)
    return [
        " / ".join(format_value(value) for value in record)
        for record in rows.itertuples(index=False, name=None)  # at most MAX_EXAMPLES rows
    ]
