"""Writing one sheet: a title, notes, and blocks of data laid out as Excel tables.

Every sheet has the same shape, so the workbook reads consistently:

    row 1   title
    row 2   subtitle (data source, when the result was produced)
    row 3   SIMULATED DATA banner (simulated datasets only)
    ...     notes, one sentence per row
    (blank)
    r       block titles
    r + 1   block headers  <- frozen: headers stay visible while scrolling
    r + 2.. block rows

Blocks sit side by side, separated by one empty column, so each column belongs to exactly one
block and gets a width that fits it. Each block with rows becomes a native Excel table (banded
rows, its own filter buttons). Charts go to the right of the blocks, so they never cover data.

Values are written with explicit number formats (`Kind`): money in the dataset's currency (see
`money_format`), shares as percentages (stored as fractions, so Excel can compute with them),
elasticities with 3 decimals, dates as "8 Oct 2025". NaN or infinite numbers are written as
empty cells.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Literal

from openpyxl.chart import LineChart, Reference, ScatterChart, Series
from openpyxl.chart.axis import ChartLines
from openpyxl.chart.marker import Marker
from openpyxl.chart.shapes import GraphicalProperties
from openpyxl.drawing.line import LineProperties
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.worksheet.worksheet import Worksheet

from pricelab.schema import PriceUnit
from pricelab.text import CURRENCY_SIGNS

Kind = Literal[
    "text", "int", "units", "number", "money", "pct", "coef", "score", "pvalue", "date",
    "datetime", "bool",
]  # fmt: skip

NUMBER_FORMATS: dict[Kind, str] = {
    "text": "General",
    "int": "#,##0",
    "units": "#,##0.0",
    "number": "#,##0.00",
    "money": "#,##0.00",
    "pct": "0.0%",
    "coef": "0.000",
    "score": "0.000",
    "pvalue": '[<0.0001]"<0.0001";0.0000',
    "date": "d mmm yyyy",
    "datetime": "d mmm yyyy hh:mm",
    "bool": "General",
}
"""Excel number formats. Percentages are stored as fractions (0.25 shows as 25.0%). "money" is
the format for an unknown currency; a sheet replaces it with `money_format` of its dataset."""


def money_format(price_unit: PriceUnit, currency: str | None) -> str:
    """The Excel format of money cells, written like `text.money`: "₾1,450.00" for currencies
    with a sign, "1,450.00 CHF" for other codes, a plain number for an unknown currency and
    for shares of the list price (the sheet's notes say what those mean)."""
    if price_unit != "currency" or currency is None:
        return NUMBER_FORMATS["money"]
    if currency in CURRENCY_SIGNS:
        return f'"{CURRENCY_SIGNS[currency]}"#,##0.00'
    return f'#,##0.00" {currency}"'


# Palette: the dataviz skill's reference instance (categorical slots 1-4) and neutral inks.
INK = "191919"
INK_MUTED = "666666"
GRID_INK = "D9D9D9"
HEADER_FILL = "1F3864"
BANNER_FILL = "FFF1E0"
BANNER_INK = "8A4B00"
SERIES_COLORS = ("257DE0", "F47230", "00B894", "F2A600")

_TABLE_STYLE = "TableStyleMedium2"
_MIN_WIDTH, _MAX_WIDTH = 8.0, 60.0
_WIDTH_SAMPLE_ROWS = 300
_CHART_WIDTH_CM, _CHART_HEIGHT_CM = 18.0, 9.0
_CHART_ROWS = 20  # rows a chart of that height covers, for stacking several charts
_LINE_WIDTH_EMU = 25400  # 2 pt (12700 EMU per point)
_THIN_LINE_EMU = 12700


@dataclass(frozen=True)
class Column:
    header: str
    kind: Kind = "text"


@dataclass(frozen=True)
class Cell:
    """A value with its own format: for key-value blocks whose rows mix units."""

    value: Any
    kind: Kind


@dataclass
class Block:
    """A titled rectangle of data, written as one Excel table."""

    title: str
    table_name: str
    columns: list[Column]
    rows: list[list[Any]]


@dataclass(frozen=True)
class ChartSpec:
    """A native Excel chart of one block: x from one column, one line per y column."""

    block: str
    """`table_name` of the block it plots."""
    title: str
    x_column: int
    y_columns: tuple[int, ...]
    x_title: str
    y_title: str
    kind: Literal["scatter", "line"] = "line"
    dashed: tuple[int, ...] = ()
    """y columns drawn as thin dashed lines (interval bounds), in the colour of the first line."""


@dataclass
class SheetContent:
    name: str
    title: str
    subtitle: str
    simulated: bool = False
    notes: list[str] = field(default_factory=list)
    blocks: list[Block] = field(default_factory=list)
    charts: list[ChartSpec] = field(default_factory=list)
    money_format: str = NUMBER_FORMATS["money"]
    """Excel format of the "money" cells: see `money_format`."""


SIMULATED_BANNER = (
    "SIMULATED DATA: these results come from a simulated market. They show that the methods "
    "recover known true values; they are not facts about a real market."
)


# --------------------------------------------------------------------------- cell values


def excel_value(value: Any) -> Any:
    """A value openpyxl can write: no NaN/inf, no time zones, booleans as yes/no."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, datetime) and value.tzinfo is not None:
        # Excel has no time zones: store the UTC wall-clock time (headers say "UTC").
        return value.astimezone(UTC).replace(tzinfo=None)
    return value


def _display_width(value: Any, kind: Kind) -> int:
    """Approximate characters the formatted value needs."""
    if value is None:
        return 0
    if isinstance(value, datetime):
        return 17
    if isinstance(value, date):
        return 11
    if isinstance(value, int | float) and not isinstance(value, bool):
        if kind == "pct":
            return len(f"{100 * value:.1f}%")
        if kind in ("coef", "score", "pvalue"):
            return len(f"{value:.4f}")
        text = f"{value:,.2f}" if kind in ("number", "money", "units") else f"{value:,}"
        return len(text) + (4 if kind == "money" else 0)
    return len(str(value))


# --------------------------------------------------------------------------- writing


def write_sheet(ws: Worksheet, content: SheetContent) -> None:
    """Write title, notes and blocks; size columns; freeze the header row; add charts."""
    ws.title = content.name
    ws.sheet_view.showGridLines = False
    total_columns = sum(len(b.columns) + 1 for b in content.blocks)

    ws.cell(row=1, column=1, value=content.title).font = Font(bold=True, size=14, color=HEADER_FILL)
    ws.cell(row=2, column=1, value=content.subtitle).font = Font(color=INK_MUTED)
    row = 3
    if content.simulated:
        _banner(ws, row, max(total_columns, 10))
        row += 1
    for note in content.notes:
        ws.cell(row=row, column=1, value=note).font = Font(italic=True, color=INK_MUTED)
        row += 1
    if not content.blocks:
        return

    title_row, header_row = row + 1, row + 2
    start = 1
    positions: dict[str, tuple[int, int, int]] = {}
    for block in content.blocks:
        last_row = _write_block(ws, block, title_row, header_row, start, content.money_format)
        positions[block.table_name] = (start, header_row, last_row)
        start += len(block.columns) + 1
    ws.freeze_panes = ws.cell(row=header_row + 1, column=1)

    for index, chart in enumerate(content.charts):
        anchor = f"{get_column_letter(start + 1)}{header_row + index * (_CHART_ROWS + 2)}"
        _add_chart(ws, chart, positions[chart.block], anchor)


def _banner(ws: Worksheet, row: int, width: int) -> None:
    fill = PatternFill("solid", fgColor=BANNER_FILL)
    for column in range(1, width + 1):
        ws.cell(row=row, column=column).fill = fill
    cell = ws.cell(row=row, column=1, value=SIMULATED_BANNER)
    cell.font = Font(bold=True, color=BANNER_INK)


def _write_block(
    ws: Worksheet,
    block: Block,
    title_row: int,
    header_row: int,
    start: int,
    money: str = NUMBER_FORMATS["money"],
) -> int:
    """Write one block, with `money` as the format of money cells; return its last row."""
    ws.cell(row=title_row, column=start, value=block.title).font = Font(
        bold=True, size=12, color=INK
    )
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill("solid", fgColor=HEADER_FILL)
    for offset, column in enumerate(block.columns):
        cell = ws.cell(row=header_row, column=start + offset, value=column.header)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=False)

    widths = [len(column.header) + 2 for column in block.columns]
    for r, values in enumerate(block.rows, start=header_row + 1):
        for offset, (column, raw) in enumerate(zip(block.columns, values, strict=True)):
            value, kind = (raw.value, raw.kind) if isinstance(raw, Cell) else (raw, column.kind)
            cell = ws.cell(row=r, column=start + offset, value=excel_value(value))
            cell.number_format = money if kind == "money" else NUMBER_FORMATS[kind]
            if column.kind == "text" and isinstance(raw, Cell):
                # Key-value blocks mix text and numbers in one column: align them all left.
                cell.alignment = Alignment(horizontal="left")
            if r - header_row <= _WIDTH_SAMPLE_ROWS:
                widths[offset] = max(widths[offset], _display_width(cell.value, kind) + 2)
    for offset, width in enumerate(widths):
        letter = get_column_letter(start + offset)
        ws.column_dimensions[letter].width = min(max(width, _MIN_WIDTH), _MAX_WIDTH)

    last_row = header_row + len(block.rows)
    if block.rows:
        end = get_column_letter(start + len(block.columns) - 1)
        ref = f"{get_column_letter(start)}{header_row}:{end}{last_row}"
        table = Table(displayName=block.table_name, ref=ref)
        table.tableStyleInfo = TableStyleInfo(name=_TABLE_STYLE, showRowStripes=True)
        ws.add_table(table)
    else:
        ws.cell(row=header_row + 1, column=start, value="No rows.").font = Font(
            italic=True, color=INK_MUTED
        )
        last_row += 1
    return last_row


def _nice_bounds(low: float, high: float) -> tuple[float, float]:
    """Round an axis range outwards to a multiple of a 1-2-5 step (about 5 to 10 ticks)."""
    if not math.isfinite(low) or not math.isfinite(high):
        return 0.0, 1.0
    if high <= low:
        high = low + max(abs(low), 1.0)
    raw_step = (high - low) / 6.0
    magnitude = 10.0 ** math.floor(math.log10(raw_step))
    step = next(m * magnitude for m in (1.0, 2.0, 5.0, 10.0) if m * magnitude >= raw_step)
    return math.floor(low / step) * step, math.ceil(high / step) * step


def _axis_format(low: float, high: float) -> str:
    """Enough decimals for the ticks of an axis from `low` to `high` (about six steps)."""
    span = high - low
    if span >= 6:
        return "#,##0"
    return "#,##0.0" if span >= 0.6 else "#,##0.00"


def _column_values(ws: Worksheet, column: int, first: int, last: int) -> list[float]:
    values = (ws.cell(row=r, column=column).value for r in range(first, last + 1))
    return [float(v) for v in values if isinstance(v, int | float) and not isinstance(v, bool)]


def _light_gridlines() -> ChartLines:
    return ChartLines(spPr=GraphicalProperties(ln=LineProperties(solidFill=GRID_INK)))


def _add_chart(ws: Worksheet, spec: ChartSpec, position: tuple[int, int, int], anchor: str) -> None:
    """One line per y column; thin dashed lines for interval bounds; axes fitted to the data."""
    start, header_row, last_row = position
    first_data = header_row + 1
    if last_row < first_data:
        return
    x_ref = Reference(ws, min_col=start + spec.x_column, min_row=first_data, max_row=last_row)
    chart: ScatterChart | LineChart = ScatterChart() if spec.kind == "scatter" else LineChart()
    chart.width, chart.height = _CHART_WIDTH_CM, _CHART_HEIGHT_CM
    chart.title = spec.title
    chart.x_axis.title = spec.x_title
    chart.y_axis.title = spec.y_title
    # Titles and the legend get their own space instead of being drawn over the plot.
    for title in (chart.title, chart.x_axis.title, chart.y_axis.title):
        title.overlay = False
    chart.legend.position = "b"
    chart.legend.overlay = False
    # openpyxl 3.1 leaves `delete` unset, and recent Excel then hides the axes.
    chart.x_axis.delete = False
    chart.y_axis.delete = False
    chart.y_axis.majorGridlines = _light_gridlines()
    chart.x_axis.majorGridlines = None

    solid = [c for c in spec.y_columns if c not in spec.dashed]
    y_values: list[float] = []
    for y_column in spec.y_columns:
        y_values += _column_values(ws, start + y_column, first_data, last_row)
        y_ref = Reference(ws, min_col=start + y_column, min_row=header_row, max_row=last_row)
        if isinstance(chart, ScatterChart):
            series = Series(y_ref, x_ref, title_from_data=True)
            chart.series.append(series)
        else:
            chart.add_data(y_ref, titles_from_data=True)
            series = chart.series[-1]
        dashed = y_column in spec.dashed
        color = SERIES_COLORS[0] if dashed else SERIES_COLORS[solid.index(y_column) % 4]
        series.marker = Marker(symbol="none")
        series.smooth = False
        series.graphicalProperties.line.solidFill = color
        series.graphicalProperties.line.width = _THIN_LINE_EMU if dashed else _LINE_WIDTH_EMU
        if dashed:
            series.graphicalProperties.line.dashStyle = "dash"

    chart.y_axis.number_format = "#,##0"
    if y_values:
        low, high = _nice_bounds(min(y_values), max(y_values))
        chart.y_axis.scaling.min, chart.y_axis.scaling.max = low, high
        chart.y_axis.number_format = _axis_format(low, high)
    if isinstance(chart, LineChart):
        chart.set_categories(x_ref)
        chart.x_axis.number_format = "d mmm"
        n_points = last_row - header_row
        skip = max(1, n_points // 8)  # about eight date labels, whatever the length
        chart.x_axis.tickLblSkip = skip
        chart.x_axis.tickMarkSkip = skip
    else:
        x_values = _column_values(ws, start + spec.x_column, first_data, last_row)
        chart.x_axis.number_format = "#,##0"
        if x_values:
            low, high = _nice_bounds(min(x_values), max(x_values))
            chart.x_axis.scaling.min, chart.x_axis.scaling.max = low, high
            chart.x_axis.number_format = _axis_format(low, high)
    ws.add_chart(chart, anchor)
