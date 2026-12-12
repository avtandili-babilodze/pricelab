"""Storing uploaded files and reading them into raw tables (CSV, XLSX, XLS).

An upload is saved as `<uploads_dir>/<file_id>/<sanitised filename>`. The file id is random,
so two uploads with the same name never collide, and it is checked against a strict pattern
before use, so a crafted id cannot point outside `uploads_dir`.

Reading keeps every cell *raw* (CSV cells as text, Excel cells as Excel gives them); typing is
the job of `parsing.py`, which can then report exactly which values it could not read.
"""

from __future__ import annotations

import csv
import io
import re
import threading
import uuid
from collections import Counter, OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import xlrd

from pricelab.errors import InvalidInput, NotFound
from pricelab.text import listing, number

FileFormat = Literal["csv", "xlsx", "xls"]

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
"""Uploads above 100 MB are refused (a two-year daily table of 1,000 products is ~30 MB)."""

ALLOWED_SUFFIXES: dict[str, FileFormat] = {
    ".csv": "csv",
    ".txt": "csv",
    ".tsv": "csv",
    ".xlsx": "xlsx",
    ".xlsm": "xlsx",
    ".xls": "xls",
}
_FILE_ID = re.compile(r"^up[0-9a-f]{10}$")
_WINDOWS_RESERVED = re.compile(r"^(con|prn|aux|nul|com\d|lpt\d)$", re.IGNORECASE)
_ZIP_MAGIC = b"PK\x03\x04"
_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_DELIMITERS = (",", ";", "\t", "|")
_SNIFF_LINES = 50


# --------------------------------------------------------------------------- storing


def sanitise_filename(filename: str) -> str:
    """A safe file name: no folders, no control or shell characters, at most 100 characters.

    Letters of any script are kept (Georgian and Cyrillic names stay readable).
    """
    base = re.split(r"[\\/]", filename.strip())[-1]
    stem, dot, suffix = base.rpartition(".")
    if not dot:
        stem, suffix = base, ""
    stem = re.sub(r"[^\w.\- ]", "_", stem).strip(" .")
    suffix = re.sub(r"[^\w]", "", suffix)
    if not stem or _WINDOWS_RESERVED.match(stem):
        stem = f"upload_{stem}" if stem else "upload"
    stem = stem[: 100 - len(suffix) - 1]
    return f"{stem}.{suffix.lower()}" if suffix else stem


def new_file_id() -> str:
    return "up" + uuid.uuid4().hex[:10]


def save_upload(uploads_dir: Path, filename: str, content: bytes) -> str:
    """Store an upload and return its new file id. Refuses empty, huge or unknown files."""
    safe_name = sanitise_filename(filename)
    suffix = Path(safe_name).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        allowed = listing(sorted(ALLOWED_SUFFIXES), "or")
        raise InvalidInput(f"{filename!r} is not a supported file type: upload a {allowed} file.")
    if not content:
        raise InvalidInput(f"{filename!r} is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        mb = len(content) / 1024**2
        raise InvalidInput(
            f"{filename!r} is {number(mb, 1)} MB; the limit is "
            f"{number(MAX_UPLOAD_BYTES // 1024**2)} MB."
        )
    file_id = new_file_id()
    folder = uploads_dir / file_id
    folder.mkdir(parents=True, exist_ok=False)
    (folder / safe_name).write_bytes(content)
    return file_id


def upload_path(uploads_dir: Path, file_id: str) -> Path:
    """The stored file of an upload. Raises `NotFound` for an unknown or malformed id."""
    if not _FILE_ID.match(file_id):
        raise NotFound(f"No uploaded file with id {file_id!r}.")
    folder = uploads_dir / file_id
    files = sorted(p for p in folder.glob("*") if p.is_file()) if folder.is_dir() else []
    if not files:
        raise NotFound(f"No uploaded file with id {file_id!r}.")
    return files[0]


# --------------------------------------------------------------------------- reading


@dataclass(frozen=True)
class RawTable:
    """The cells of one sheet (or CSV file) with a cleaned header, all values still raw."""

    frame: pd.DataFrame
    sheets: list[str]
    sheet: str | None
    encoding: str | None = None
    delimiter: str | None = None


def detect_format(path: Path) -> FileFormat:
    """By content first (XLSX is a zip, XLS an OLE2 container), then by file extension."""
    with path.open("rb") as handle:
        head = handle.read(8)
    if head.startswith(_ZIP_MAGIC):
        return "xlsx"
    if head.startswith(_OLE2_MAGIC):
        return "xls"
    return ALLOWED_SUFFIXES.get(path.suffix.lower(), "csv")


def decode_text(content: bytes) -> tuple[str, str]:
    """Decode a text file, trying UTF-8 (with or without BOM), then cp1251, then latin-1.

    cp1251 (Cyrillic Windows) comes before latin-1 because exports from Russian-language
    accounting software are common in Georgia. latin-1 accepts any byte, so it always succeeds:
    a file in another code page decodes without error but shows wrong letters, which the
    preview makes visible.
    """
    if content.startswith(b"\xef\xbb\xbf"):
        return content[3:].decode("utf-8", errors="replace"), "utf-8-sig"
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        return content.decode("utf-16"), "utf-16"
    for encoding in ("utf-8", "cp1251"):
        try:
            return content.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return content.decode("latin-1"), "latin-1"


def sniff_delimiter(text: str) -> str:
    """The delimiter that splits the first lines into the most consistent number of fields.

    Each candidate splits the first 50 non-empty lines (respecting quotes); its score is the
    share of lines with the most common field count, then that field count. A single-column
    file scores 0 for every candidate and falls back to ",".
    """
    lines = [line for line in text.splitlines() if line.strip()][:_SNIFF_LINES]
    best, best_score = ",", (0.0, 0)
    for delimiter in _DELIMITERS:
        counts = [len(row) for row in csv.reader(lines, delimiter=delimiter)]
        if not counts:
            continue
        width, freq = Counter(counts).most_common(1)[0]
        score = (freq / len(counts), width) if width > 1 else (0.0, 0)
        if score > best_score:
            best, best_score = delimiter, score
    return best


def _clean_header(values: list[object]) -> list[str]:
    """Header cells as unique, non-empty strings ("Price", "Price_2"; blank -> "column_3")."""
    names: list[str] = []
    seen: Counter[str] = Counter()
    for i, value in enumerate(values):
        if value is None or (isinstance(value, float) and pd.isna(value)):
            text = ""
        elif isinstance(value, float) and value.is_integer():
            text = str(int(value))
        else:
            text = str(value)
        name = " ".join(text.split()) or f"column_{i + 1}"
        seen[name] += 1
        names.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    return names


def _header_row(cells: pd.DataFrame) -> int:
    """Index of the header row: the first row with at least two filled cells.

    Exports often start with a title line ("Sales report 2024") and a blank line; those rows
    have at most one filled cell and are skipped. A one-column file uses its first row.
    """
    filled = cells.notna().sum(axis=1).to_numpy()
    needed = min(2, cells.shape[1])
    candidates = (filled >= needed).nonzero()[0]
    return int(candidates[0]) if len(candidates) else 0


def _with_header(cells: pd.DataFrame) -> pd.DataFrame:
    """Use the header row as column names; drop empty rows and empty unnamed columns."""
    if cells.empty:
        return pd.DataFrame()
    top = _header_row(cells)
    raw_header = cells.iloc[top].tolist()
    header = _clean_header(raw_header)
    body = cells.iloc[top + 1 :].reset_index(drop=True)
    body.columns = header
    body = body.dropna(how="all")
    keep = [
        name
        for name, original in zip(header, raw_header, strict=True)
        if not (pd.isna(original) and body[name].isna().all())
    ]
    return body[keep].reset_index(drop=True)


def _read_csv(path: Path) -> RawTable:
    text, encoding = decode_text(path.read_bytes())
    delimiter = sniff_delimiter(text)
    lines = [line for line in text.splitlines() if line.strip()][:_SNIFF_LINES]
    width = max((len(row) for row in csv.reader(lines, delimiter=delimiter)), default=1)
    cells = pd.read_csv(
        io.StringIO(text),
        sep=delimiter,
        header=None,
        names=list(range(width)),  # pads short rows (title lines) with empty cells
        dtype=str,
        keep_default_na=False,
        na_values=[""],
        skip_blank_lines=True,
        engine="python" if delimiter == "|" else "c",
    )
    return RawTable(_with_header(cells), [], None, encoding, delimiter)


@contextmanager
def _reading(path: Path, fmt: FileFormat) -> Iterator[None]:
    """Turn any reader failure into `InvalidInput`: it is a problem with the user's file."""
    try:
        yield
    except InvalidInput:
        raise
    except Exception as exc:
        raise InvalidInput(f"Could not read {path.name} as {fmt.upper()}: {exc}") from exc


def excel_sheets(path: Path, fmt: FileFormat) -> list[str]:
    with _reading(path, fmt):
        if fmt == "xls":
            with _open_xls(path) as book:
                return [str(name) for name in book.sheet_names()]
        with pd.ExcelFile(path, engine="openpyxl") as book:
            return [str(name) for name in book.sheet_names]


def _open_xls(path: Path) -> xlrd.Book:
    # xlrd logs format chatter (missing code page, ...) to stdout unless given a log file.
    return xlrd.open_workbook(str(path), on_demand=True, logfile=io.StringIO())


def _xls_cells(book: xlrd.Book, sheet: str) -> pd.DataFrame:
    """The cells of one XLS sheet as Python values (dates as Timestamps, blanks as None).

    Works column by column (XLS sheets have at most 65,536 rows): Excel stores dates as day
    numbers counted from 1899-12-30 (or from 1904-01-01 in old Mac workbooks, `datemode` 1).
    """
    worksheet = book.sheet_by_name(sheet)
    epoch = pd.Timestamp("1904-01-01" if book.datemode == 1 else "1899-12-30")
    columns: dict[int, np.ndarray] = {}
    for c in range(worksheet.ncols):
        values = np.array(worksheet.col_values(c), dtype=object)
        types = np.array(worksheet.col_types(c))
        blank = np.isin(types, [xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK, xlrd.XL_CELL_ERROR])
        values[blank] = None
        dates = types == xlrd.XL_CELL_DATE
        if dates.any():
            days = pd.to_timedelta(values[dates].astype(float), unit="D")
            values[dates] = list(epoch + days)
        flags = types == xlrd.XL_CELL_BOOLEAN
        values[flags] = values[flags].astype(bool)
        columns[c] = values
    return pd.DataFrame(columns)


def read_excel_head(path: Path, sheet: str, nrows: int) -> pd.DataFrame:
    """The first `nrows` rows of one Excel sheet, header applied (for choosing a sheet)."""
    fmt = detect_format(path)
    with _reading(path, fmt):
        if fmt == "xls":
            with _open_xls(path) as book:
                cells = _xls_cells(book, sheet).head(nrows + 1)
        else:
            cells = pd.read_excel(
                path,
                sheet_name=sheet,
                header=None,
                dtype=object,
                engine="openpyxl",
                nrows=nrows + 1,
            )
        return _with_header(cells)


def _read_excel(path: Path, fmt: FileFormat, sheet: str | None) -> RawTable:
    sheets = excel_sheets(path, fmt)
    if not sheets:
        raise InvalidInput(f"{path.name} has no sheets.")
    chosen = sheet if sheet is not None else sheets[0]
    if chosen not in sheets:
        raise InvalidInput(
            f"{path.name} has no sheet {chosen!r}; its sheets are {listing(map(repr, sheets))}."
        )
    if fmt == "xls":
        with _open_xls(path) as book:
            cells = _xls_cells(book, chosen)
    else:
        cells = pd.read_excel(path, sheet_name=chosen, header=None, dtype=object, engine="openpyxl")
    return RawTable(_with_header(cells), sheets, chosen)


class _RawCache:
    """The last few files read, so preview -> validate -> commit reads each file once.

    Keyed by path, size and modification time, so a changed file is read again.
    """

    def __init__(self, slots: int = 4) -> None:
        self._items: OrderedDict[tuple[str, int, int, str | None], RawTable] = OrderedDict()
        self._slots = slots
        self._lock = threading.Lock()

    def get_or_read(self, path: Path, sheet: str | None) -> RawTable:
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns, sheet)
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
        table = read_raw_uncached(path, sheet)
        with self._lock:
            self._items[key] = table
            while len(self._items) > self._slots:
                self._items.popitem(last=False)
        return table


_CACHE = _RawCache()


def read_raw_uncached(path: Path, sheet: str | None = None) -> RawTable:
    fmt = detect_format(path)
    with _reading(path, fmt):
        return _read_csv(path) if fmt == "csv" else _read_excel(path, fmt, sheet)


def read_raw(path: Path, sheet: str | None = None) -> RawTable:
    """Read a stored upload (cached). `sheet` is ignored for CSV files."""
    if detect_format(path) == "csv":
        sheet = None
    return _CACHE.get_or_read(path, sheet)
