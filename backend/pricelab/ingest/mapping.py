"""Guess which uploaded column holds which schema column.

Each (target, source) pair gets a score in [0, 1]:

1. **Name evidence** `n`, from the best of these rules (names are normalised first: lower case,
   accents removed, camelCase split, punctuation to "_"):
   - exact match with the target name ............................ 1.00
   - exact match with a synonym (schema or `EXTRA_SYNONYMS`) ....... 0.90
   - every word of a candidate name appears in the source name ..... 0.60 + 0.20 * coverage,
     where coverage = (words in the candidate) / (words in the source)
   - fuzzy similarity r >= 0.75 (difflib ratio, catches typos) ..... 0.75 * r
     (not for yes/no flags, where similar names can mean opposites: "stock" vs "stockout")
2. **Content evidence** `c` in [0, 1] from the first rows: the share of values that parse as
   the target's kind (dates for a date column, numbers for a number column, yes/no for a flag).
   The score is `n * (0.4 + 0.6 * c)`, so a well-named column with the wrong content (a
   "Stock" column holding yes/no cannot be a stock *level*) drops below the threshold.
3. **Content-only hints** when no name matches: a column of dates is a likely `date` (0.6); a
   column of stock phrases ("in stock" / "sold out") is a likely stock flag (0.6). Plain yes/no
   is used only for competitor `in_stock` with a stock-like name, because "yes" in a column
   called "Stock" means *in* stock, which is the opposite of our `stockout` flag.

The final mapping is a maximum-weight one-to-one matching (Hungarian algorithm,
`scipy.optimize.linear_sum_assignment`): no source column is used twice, and the total score
is as large as possible. Pairs scoring below `MIN_CONFIDENCE` are left unmapped.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from pricelab.ingest.parsing import bool_like_share, date_like_share, is_blank, parse_numbers
from pricelab.schema import ColumnMappingEntry, ColumnSpec, TableSpec

MIN_CONFIDENCE = 0.45
"""Below this score a guess is not made (the column stays unmapped for the user to choose)."""

CONTENT_SAMPLE_ROWS = 500

EXTRA_SYNONYMS: dict[str, tuple[str, ...]] = {
    # English variants not in the schema, plus Georgian and Russian headers, which local
    # retail exports often use.
    "date": ("data", "period", "თარიღი", "дата"),
    "product_id": ("product_code", "code", "barcode", "ean", "კოდი", "არტიკული", "артикул"),
    "units_sold": ("units_sold", "qty_sold", "sold_qty", "რაოდენობა", "количество"),
    "price": ("price_gel", "ფასი", "цена"),
    "original_price": ("full_price", "price_before", "ძველი_ფასი", "старая_цена"),
    "stock_on_hand": ("stock_qty", "inventory_level", "მარაგი", "остаток"),
    "cost": ("cost_price", "თვითღირებულება", "себестоимость"),
    "competitor": ("competitor_name", "კონკურენტი", "конкурент"),
    "category": ("product_category", "კატეგორია", "категория"),
    "brand": ("ბრენდი", "бренд"),
    "name": ("დასახელება", "наименование", "название"),
    "event": ("event_key",),
}

_STOCK_WORDS = frozenset({"stock", "instock", "avail", "available", "availability"})


def normalise_name(name: object) -> str:
    """A comparable form of a column name: "SalePrice (GEL)" -> "sale_price_gel"."""
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name))
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^\w]+", "_", text.lower())
    return re.sub(r"_+", "_", text).strip("_")


def _words(name: str) -> frozenset[str]:
    return frozenset(w for w in name.split("_") if w)


@dataclass(frozen=True)
class ColumnProfile:
    """What the first rows of a source column look like."""

    numeric_share: float
    date_share: float
    yes_no_share: float
    stock_phrase_share: float


def profile_column(values: pd.Series) -> ColumnProfile:
    present = values[~is_blank(values)]
    if present.empty:
        return ColumnProfile(0.0, 0.0, 0.0, 0.0)
    numbers = parse_numbers(present)
    numeric = float(numbers.values.notna().mean())
    yes_no, phrases = bool_like_share(present)
    return ColumnProfile(numeric, date_like_share(present), yes_no, phrases)


def name_score(target: ColumnSpec, source: str) -> float:
    """Name evidence that `source` (already normalised) is `target`."""
    if source == target.name:
        return 1.0
    synonyms = {normalise_name(s) for s in (*target.synonyms, *EXTRA_SYNONYMS.get(target.name, ()))}
    if source in synonyms:
        return 0.9
    source_words = _words(source)
    best = 0.0
    for candidate in (target.name, *synonyms):
        cand_words = _words(candidate)
        if cand_words and source_words and cand_words <= source_words:
            best = max(best, 0.6 + 0.2 * len(cand_words) / len(source_words))
        if target.kind == "bool":
            # No fuzzy matching for flags: "stock" and "stockout" are similar strings with
            # opposite meanings.
            continue
        ratio = difflib.SequenceMatcher(None, source, candidate).ratio()
        if ratio >= 0.75:
            best = max(best, 0.75 * ratio)
    return best


def content_fit(target: ColumnSpec, profile: ColumnProfile) -> float:
    """How well the content matches the target's kind, in [0, 1]."""
    if target.kind == "date":
        # Bare numbers can be Excel serial dates, so a numeric column is not ruled out.
        return max(profile.date_share, 0.5 * profile.numeric_share)
    if target.kind == "float":
        return profile.numeric_share
    if target.kind == "bool":
        return max(profile.yes_no_share, profile.stock_phrase_share)
    return 1.0


def content_only_score(target: ColumnSpec, source: str, profile: ColumnProfile) -> float:
    if target.kind == "date" and profile.date_share >= 0.9:
        return 0.6
    if target.kind == "bool" and profile.stock_phrase_share >= 0.9:
        return 0.6
    is_stock_named = bool(_words(source) & _STOCK_WORDS)
    if target.name == "in_stock" and profile.yes_no_share >= 0.9 and is_stock_named:
        return 0.55
    return 0.0


def score_matrix(spec: TableSpec, frame: pd.DataFrame) -> np.ndarray:
    """Scores, shape (number of targets, number of source columns)."""
    sample = frame.head(CONTENT_SAMPLE_ROWS)
    sources = [str(c) for c in frame.columns]
    normalised = [normalise_name(s) for s in sources]
    profiles = [profile_column(sample[col]) for col in frame.columns]
    scores = np.zeros((len(spec.columns), len(sources)))
    for i, target in enumerate(spec.columns):
        for j, (source, profile) in enumerate(zip(normalised, profiles, strict=True)):
            by_name = name_score(target, source)
            scored = by_name * (0.4 + 0.6 * content_fit(target, profile)) if by_name else 0.0
            scores[i, j] = max(scored, content_only_score(target, source, profile))
    return scores


def guess_mapping(spec: TableSpec, frame: pd.DataFrame) -> list[ColumnMappingEntry]:
    """The most likely source column for every target column of `spec` (one-to-one)."""
    sources = [str(c) for c in frame.columns]
    chosen: dict[str, tuple[str, float]] = {}
    if sources:
        scores = score_matrix(spec, frame)
        rows, cols = linear_sum_assignment(scores, maximize=True)
        for i, j in zip(rows, cols, strict=True):
            if scores[i, j] >= MIN_CONFIDENCE:
                chosen[spec.columns[i].name] = (sources[j], float(scores[i, j]))
    entries = []
    for target in spec.columns:
        source, confidence = chosen.get(target.name, (None, 0.0))
        entries.append(
            ColumnMappingEntry(
                target=target.name,
                source=source,
                required=target.required,
                confidence=round(min(confidence, 1.0), 2),
            )
        )
    return entries
