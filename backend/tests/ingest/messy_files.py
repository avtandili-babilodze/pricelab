"""Builders of messy upload files for the ingest tests (written into pytest's tmp_path)."""

from __future__ import annotations

import struct
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from pricelab.ingest import save_upload
from pricelab.schema import ImportRequest, ImportTable, TableName

START = date(2025, 1, 1)


def days(n: int, start: date = START, step: int = 1) -> list[date]:
    return [start + timedelta(days=step * i) for i in range(n)]


def upload(uploads: Path, filename: str, content: bytes) -> str:
    return save_upload(uploads, filename, content)


def request(*tables: tuple[str, TableName, dict[str, str | None]], sheet: str | None = None):
    return ImportRequest(
        name="test import",
        tables=[
            ImportTable(file_id=fid, table=table, sheet=sheet, mapping=mapping)
            for fid, table, mapping in tables
        ],
    )


SALES_MAPPING: dict[str, str | None] = {
    "date": "Date",
    "product_id": "SKU",
    "units_sold": "Qty",
    "price": "Sale Price",
    "original_price": "List Price",
    "stock_on_hand": "Stock",
}


def sales_rows(products: dict[str, int], *, price: float = 100.0) -> list[dict[str, object]]:
    """Clean daily rows: every product sells every day of its range, no problems."""
    rows = []
    for k, (product, n_days) in enumerate(products.items()):
        for i, day in enumerate(days(n_days)):
            discounted = i % 5 == 0
            rows.append(
                {
                    "Date": day.isoformat(),
                    "SKU": product,
                    "Qty": (i * 7 + k) % 5,
                    "Sale Price": price * (0.9 if discounted else 1.0),
                    "List Price": price,
                    "Stock": 20 - (i % 15),  # always >= the units sold (at most 4)
                }
            )
    return rows


def csv_bytes(rows: list[dict[str, object]], *, sep: str = ",", encoding: str = "utf-8") -> bytes:
    return pd.DataFrame(rows).to_csv(index=False, sep=sep).encode(encoding)


def clean_sales_csv(products: dict[str, int] | None = None) -> bytes:
    return csv_bytes(sales_rows(products or {"A": 40, "B": 40}))


def semicolon_cp1251_csv() -> bytes:
    """Russian headers, ';' delimiter, day-first dates, '1 299,50' numbers, cp1251 encoding."""
    lines = ["Дата;Артикул;Количество;Цена;Старая цена;Остаток"]
    for i, day in enumerate(days(35)):
        price = "1 169,10" if i % 4 == 0 else "1 299,00"
        lines.append(f"{day:%d.%m.%Y};TV-55;{i % 3};{price};1 299,00;{40 - i}")
    return ("\r\n".join(lines) + "\r\n").encode("cp1251")


def xlsx_two_sheets(path: Path) -> bytes:
    """An Excel workbook whose first sheet is notes and whose second sheet holds the sales."""
    sales = pd.DataFrame(sales_rows({"A": 35}))
    sales["Date"] = pd.to_datetime(sales["Date"])  # real Excel dates
    notes = pd.DataFrame({"Note": ["Exported from the shop system", "Prices in GEL"]})
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        notes.to_excel(writer, sheet_name="Notes", index=False)
        sales.to_excel(writer, sheet_name="Sales", index=False)
    return path.read_bytes()


def _biff_record(record_id: int, data: bytes) -> bytes:
    return struct.pack("<HH", record_id, len(data)) + data


def xls_bytes(rows: list[list[object]]) -> bytes:
    """A minimal BIFF2 worksheet (the oldest .xls format, which xlrd reads).

    Records: BOF, CODEPAGE (1252), one LABEL (text) or NUMBER (float) per cell, EOF.
    """
    out = _biff_record(0x0009, struct.pack("<HH", 0x0002, 0x0010))
    out += _biff_record(0x0042, struct.pack("<H", 1252))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = struct.pack("<HH", r, c) + b"\x00\x00\x00"
            if isinstance(value, str):
                text = value.encode("cp1252")
                out += _biff_record(0x0004, cell + struct.pack("<B", len(text)) + text)
            else:
                out += _biff_record(0x0003, cell + struct.pack("<d", float(value)))
    return out + _biff_record(0x000A, b"")
