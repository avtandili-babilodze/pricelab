"""Saving uploads safely and reading CSV / XLSX / XLS files with their quirks."""

from __future__ import annotations

from pathlib import Path

import pytest

from pricelab import ingest
from pricelab.errors import InvalidInput, NotFound
from pricelab.ingest import files
from pricelab.ingest.files import decode_text, sanitise_filename, sniff_delimiter, upload_path
from tests.ingest.messy_files import (
    clean_sales_csv,
    semicolon_cp1251_csv,
    upload,
    xls_bytes,
    xlsx_two_sheets,
)


@pytest.mark.parametrize(
    ("raw", "safe"),
    [
        ("sales.csv", "sales.csv"),
        ("../../etc/passwd.csv", "passwd.csv"),
        ("C:\\Users\\me\\Desktop\\My Sales (2024).XLSX", "My Sales _2024_.xlsx"),
        ("გაყიდვები.csv", "გაყიდვები.csv"),
        ("CON.csv", "upload_CON.csv"),
        ("....csv", "upload.csv"),
        ("x" * 300 + ".csv", "x" * 96 + ".csv"),
    ],
)
def test_sanitise_filename(raw: str, safe: str) -> None:
    assert sanitise_filename(raw) == safe


def test_save_upload_gives_a_new_id_and_keeps_the_file(tmp_path: Path) -> None:
    first = ingest.save_upload(tmp_path, "a.csv", b"x,y\n1,2\n")
    second = ingest.save_upload(tmp_path, "a.csv", b"x,y\n1,2\n")
    assert first != second
    assert first.startswith("up")
    assert len(first) == 12
    assert upload_path(tmp_path, first).read_bytes() == b"x,y\n1,2\n"


def test_save_upload_refuses_bad_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(InvalidInput, match="not a supported file type"):
        ingest.save_upload(tmp_path, "virus.exe", b"MZ")
    with pytest.raises(InvalidInput, match="empty"):
        ingest.save_upload(tmp_path, "a.csv", b"")
    monkeypatch.setattr(files, "MAX_UPLOAD_BYTES", 10)
    with pytest.raises(InvalidInput, match="limit"):
        ingest.save_upload(tmp_path, "a.csv", b"0123456789A")


def test_unknown_or_malformed_file_id(tmp_path: Path) -> None:
    for bad in ("up0000000000", "../secret", "upXYZ"):
        with pytest.raises(NotFound):
            ingest.preview_upload(tmp_path, bad, "own_sales")


def test_decode_text_encodings() -> None:
    assert decode_text("\ufeffDate,Qty".encode()) == ("Date,Qty", "utf-8-sig")
    assert decode_text("Дата;Цена".encode("cp1251")) == ("Дата;Цена", "cp1251")
    assert decode_text("Дата".encode("utf-16")) == ("Дата", "utf-16")
    assert decode_text("Prix ¤".encode())[1] == "utf-8"
    # 0x98 is undefined in cp1251, so this byte string falls through to latin-1.
    assert decode_text(b"caf\xe9 \x98")[1] == "latin-1"


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"])
def test_sniff_delimiter(delimiter: str) -> None:
    text = "\n".join(delimiter.join(row) for row in [["a", "b", "c"], ["1", "2", "3"]] * 5)
    assert sniff_delimiter(text) == delimiter


def test_sniff_delimiter_respects_quotes() -> None:
    text = 'name;price\n"Blender, 1.5 L";"1 299,50"\n"Kettle, steel";"89,90"\n'
    assert sniff_delimiter(text) == ";"


def test_preview_of_semicolon_cp1251_csv(tmp_path: Path) -> None:
    fid = upload(tmp_path, "export.csv", semicolon_cp1251_csv())
    preview = ingest.preview_upload(tmp_path, fid, "own_sales")
    assert preview.columns == ["Дата", "Артикул", "Количество", "Цена", "Старая цена", "Остаток"]
    assert preview.n_rows == 35
    assert preview.sheets == []
    assert preview.sheet is None
    assert preview.preview_rows[0]["Цена"] == "1 169,10"
    assert len(preview.preview_rows) == 20
    mapping = {m.target: m.source for m in preview.mapping}
    assert mapping["price"] == "Цена"
    assert mapping["original_price"] == "Старая цена"


def test_title_lines_and_blank_headers(tmp_path: Path) -> None:
    content = b"Sales report 2025\n\nDate,SKU,,Qty\n2025-01-01,A,,3\n2025-01-02,A,,4\n,,,\n"
    fid = upload(tmp_path, "report.csv", content)
    preview = ingest.preview_upload(tmp_path, fid, "own_sales")
    assert preview.columns == ["Date", "SKU", "Qty"]  # the empty unnamed column is dropped
    assert preview.n_rows == 2


def test_duplicate_header_names_are_made_unique(tmp_path: Path) -> None:
    fid = upload(tmp_path, "d.csv", b"Price,Price,Qty\n1,2,3\n")
    assert ingest.preview_upload(tmp_path, fid, "own_sales").columns == ["Price", "Price_2", "Qty"]


def test_xlsx_best_sheet_and_sheet_choice(tmp_path: Path) -> None:
    fid = upload(tmp_path, "book.xlsx", xlsx_two_sheets(tmp_path / "book.xlsx"))
    preview = ingest.preview_upload(tmp_path, fid, "own_sales")
    assert preview.sheets == ["Notes", "Sales"]
    assert preview.sheet == "Sales"  # the sheet that matches the sales table, not the first one
    assert preview.preview_rows[0]["Date"] == "2025-01-01"  # Excel date cell, JSON-safe
    assert isinstance(preview.preview_rows[0]["Qty"], int)
    notes = ingest.preview_upload(tmp_path, fid, "own_sales", "Notes")
    assert notes.columns == ["Note"]
    with pytest.raises(InvalidInput, match="no sheet"):
        ingest.preview_upload(tmp_path, fid, "own_sales", "Missing")


def test_xls_file(tmp_path: Path) -> None:
    content = xls_bytes(
        [["Date", "SKU", "Qty", "Price"], ["05.01.2024", "A1", 3, 10.5], ["06.01.2024", "A1", 0, 9]]
    )
    fid = upload(tmp_path, "old.xls", content)
    preview = ingest.preview_upload(tmp_path, fid, "own_sales")
    assert preview.columns == ["Date", "SKU", "Qty", "Price"]
    assert preview.preview_rows[1] == {"Date": "06.01.2024", "SKU": "A1", "Qty": 0.0, "Price": 9.0}


def test_unreadable_excel_is_invalid_input(tmp_path: Path) -> None:
    fid = upload(tmp_path, "broken.xlsx", b"PK\x03\x04 this is not a real workbook")
    with pytest.raises(InvalidInput, match="Could not read"):
        ingest.preview_upload(tmp_path, fid, "own_sales")


def test_preview_values_are_json_safe(tmp_path: Path) -> None:
    fid = upload(tmp_path, "s.csv", clean_sales_csv({"A": 3}))
    preview = ingest.preview_upload(tmp_path, fid, "own_sales")
    preview.model_dump_json()  # raises on NaN or infinity
    assert preview.n_rows == 3


def test_table_infos_follow_the_schema() -> None:
    infos = {info.name: info for info in ingest.table_infos()}
    assert set(infos) == {"own_sales", "competitor_prices", "products", "calendar"}
    assert infos["own_sales"].required
    required = [c.name for c in infos["own_sales"].columns if c.required]
    assert required == ["date", "product_id", "units_sold", "price"]
