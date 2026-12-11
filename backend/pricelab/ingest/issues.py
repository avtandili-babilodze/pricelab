"""Collecting data-quality issues while cleaning, plus small helpers for readable messages.

Severity policy (the same everywhere in the importer):

- **error**: the data cannot be used as it is (a required column is unmapped or unreadable,
  nothing is left after cleaning). The import is blocked until the user fixes it.
- **warning**: something is wrong or suspicious. The message says which automatic fix was
  applied, or, when no safe fix exists (date gaps, a suspicious unit), that nothing was changed
  and what the user can do.
- **info**: worth knowing, nothing was changed (for example products with little history).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

from pricelab.schema import IssueCode, TableName, ValidationIssue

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


def plural(count: int, singular: str, plural_form: str | None = None) -> str:
    """'1 row', '3 rows', '2 product-days'."""
    word = singular if count == 1 else (plural_form or f"{singular}s")
    return f"{count:,} {word}"


def percent(share: float) -> str:
    return f"{100 * share:.0f}%" if share >= 0.01 else f"{100 * share:.1f}%"


def format_value(value: object) -> str:
    """A cell for a message: dates as YYYY-MM-DD, floats with at most 4 decimals."""
    if value is None or value is pd.NaT or (isinstance(value, float) and value != value):
        return "(blank)"
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, float):
        rounded = round(value, 4)
        return str(int(rounded)) if rounded.is_integer() else str(rounded)
    return str(value)


def row_examples(frame: pd.DataFrame, mask: pd.Series, columns: tuple[str, ...]) -> list[str]:
    """A few affected rows as 'value / value', e.g. '2025-01-06 / TV-55 / 3'."""
    rows = frame.loc[mask, [c for c in columns if c in frame.columns]].head(MAX_EXAMPLES)
    return [
        " / ".join(format_value(value) for value in record)
        for record in rows.itertuples(index=False, name=None)  # at most MAX_EXAMPLES rows
    ]
