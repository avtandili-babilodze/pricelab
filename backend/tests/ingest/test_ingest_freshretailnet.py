"""The FreshRetailNet-50K adapter, sample selection, download checks and the committed sample."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pricelab import ingest
from pricelab.errors import NotFound
from pricelab.ingest import freshretailnet as frn
from pricelab.ingest import samples
from pricelab.schema import Dataset

DATES = pd.date_range("2024-03-28", "2024-04-10")  # Thu 28 Mar .. Wed 10 Apr
DAY_OFF = {"2024-03-30", "2024-03-31", "2024-04-04", "2024-04-05", "2024-04-06"}


def frn_frame(
    series: list[tuple[int, int, int]], *, seed: int = 0, dates: pd.DatetimeIndex = DATES
) -> pd.DataFrame:
    """Synthetic rows with FreshRetailNet's real column names and conventions.

    `series` holds (store_id, product_id, first_category_id). The holiday flag follows the
    real data: weekends plus Qingming (4-6 April 2024).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for store, product, category in series:
        for day in dates:
            status = (rng.random(24) < 0.15).astype(np.int64)
            hourly = np.round(rng.gamma(0.5, 0.1, 24) * (1 - status), 2)
            rows.append(
                {
                    "city_id": 0,
                    "store_id": store,
                    "management_group_id": 1,
                    "first_category_id": category,
                    "second_category_id": category * 10,
                    "third_category_id": category * 100,
                    "product_id": product,
                    "dt": day.strftime("%Y-%m-%d"),
                    "sale_amount": float(hourly.sum()),
                    "hours_sale": hourly,
                    "stock_hour6_22_cnt": np.int32(status[6:22].sum()),
                    "hours_stock_status": status,
                    "discount": float(rng.choice([1.0, 1.0, 0.9, 0.75])),
                    "holiday_flag": np.int32(day.strftime("%Y-%m-%d") in DAY_OFF),
                    "activity_flag": np.int32(0),
                    "precpt": 0.0,
                    "avg_temperature": 20.0,
                    "avg_humidity": 60.0,
                    "avg_wind_level": 1.0,
                }
            )
    frame = pd.DataFrame(rows)
    frame.loc[frame["discount"] < 1, "activity_flag"] = 1
    return frame


def as_dataset(tables: frn.AdaptedTables) -> Dataset:
    return Dataset(
        id="frn",
        name="frn",
        source="sample",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        own_sales=tables.own_sales,
        products=tables.products,
        calendar=tables.calendar,
        notes=tables.notes,
    )


def test_adapter_maps_every_column() -> None:
    raw = frn_frame([(1, 10, 4), (12, 345, 16)])
    tables = frn.adapt(raw)
    sales = tables.own_sales
    as_dataset(tables).check()
    assert len(sales) == 2 * len(DATES)
    assert set(sales["product_id"]) == {"S001-P010", "S012-P345"}
    assert sales["date"].dtype == "datetime64[ns]"
    merged = sales.merge(
        raw.assign(
            product_id=frn.series_ids(raw["store_id"], raw["product_id"]),
            date=pd.to_datetime(raw["dt"]),
        ),
        on=["date", "product_id"],
    )
    assert np.allclose(merged["price"], merged["discount"])  # price ratio, list price 1.0
    assert (merged["original_price"] == 1.0).all()
    assert np.allclose(merged["units_sold"], 10 * merged["sale_amount"])  # see UNITS_SCALE
    assert (merged["stockout"] == (merged["stock_hour6_22_cnt"] > 0)).all()
    products = tables.products.set_index("product_id")
    assert products.loc["S012-P345", "category"] == "Category 16"
    assert products.loc["S012-P345", "name"] == "Product 345 at store 12"


def test_stock_hours_from_the_hourly_flags_match_the_count() -> None:
    raw = frn_frame([(1, 10, 4)], seed=3)
    from_count = frn.out_of_stock_hours(raw)
    from_hours = frn.out_of_stock_hours(raw.drop(columns="stock_hour6_22_cnt"))
    assert (from_count == from_hours).all()


def test_holiday_runs_with_a_weekday_become_events() -> None:
    calendar = frn.holiday_calendar(frn_frame([(1, 10, 4)]))
    assert calendar["date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2024-04-04",
        "2024-04-05",
        "2024-04-06",
    ]
    assert set(calendar["event"]) == {"qingming_festival"}
    assert set(calendar["kind"]) == {"holiday"}
    # The plain weekend of 30-31 March is not an event: day-of-week effects cover it.


def test_unknown_holiday_runs_get_a_generic_name() -> None:
    dates = pd.date_range("2024-07-01", "2024-07-05")  # Mon..Fri
    raw = frn_frame([(1, 10, 4)], dates=dates)
    raw["holiday_flag"] = (raw["dt"] == "2024-07-03").astype(np.int32)
    assert frn.holiday_calendar(raw)["event"].tolist() == ["public_holiday"]


def test_invalid_and_above_one_ratios() -> None:
    raw = frn_frame([(1, 10, 4)])
    raw.loc[0, "discount"] = 0.0
    raw.loc[1, "discount"] = 1.05
    tables = frn.adapt(raw)
    assert len(tables.own_sales) == len(DATES) - 1
    above = tables.own_sales.iloc[0]
    assert above["price"] == 1.05
    assert above["original_price"] == 1.05  # never a negative discount
    assert any("price ratio of 0" in note for note in tables.notes)


def test_notes_are_honest_about_the_data() -> None:
    notes = " ".join(frn.adapt(frn_frame([(1, 10, 4)])).notes)
    assert "China" in notes
    assert "not Georgian electronics" in notes
    assert "activity_flag" in notes
    assert "normalised" in notes
    assert "multiplied by 10" in notes
    assert "original price is set to 1.0" in notes
    assert "lower bound" in notes


def test_eligible_series_rules() -> None:
    raw = frn_frame([(1, 1, 4), (1, 2, 4), (1, 3, 4), (1, 4, 4)])
    raw = raw[~((raw["product_id"] == 2) & (raw["dt"] == "2024-04-01"))]  # a missing day
    raw.loc[(raw["product_id"] == 3) & (raw["dt"] == "2024-04-02"), "discount"] = 0.0
    raw.loc[raw["product_id"] == 4, "discount"] = 0.9  # constant price
    eligible = frn.eligible_series(raw)
    assert eligible["product_id"].tolist() == [1]


def test_choose_series_is_seeded_and_stratified() -> None:
    eligible = pd.DataFrame(
        {
            "store_id": np.arange(60),
            "product_id": np.arange(60),
            "category": [4] * 30 + [16] * 20 + [8] * 10,
        }
    )
    first = frn.choose_series(eligible, n_categories=2, per_category=5, seed=1)
    again = frn.choose_series(eligible, n_categories=2, per_category=5, seed=1)
    other = frn.choose_series(eligible, n_categories=2, per_category=5, seed=2)
    pd.testing.assert_frame_equal(first, again)
    assert not first.equals(other)
    assert first["category"].value_counts().to_dict() == {4: 5, 16: 5}


def test_build_sample_streams_only_the_chosen_series(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = frn_frame([(s, p, c) for s, p, c in [(1, 1, 4), (2, 2, 4), (3, 3, 16), (4, 4, 16)]])
    train = tmp_path / "train.parquet"
    raw.to_parquet(train, index=False)
    monkeypatch.setattr(frn, "SAMPLE_CATEGORIES", 2)
    monkeypatch.setattr(frn, "SAMPLE_PER_CATEGORY", 1)
    out = frn.build_sample(train, tmp_path / "sample" / "s.parquet")
    sample = pd.read_parquet(out)
    assert list(sample.columns) == list(raw.columns)
    assert sample.groupby("first_category_id")["store_id"].nunique().to_dict() == {4: 1, 16: 1}
    assert len(sample) == 2 * len(DATES)
    assert sample["dt"].is_monotonic_increasing or sample["store_id"].is_monotonic_increasing


class _FakeResponse:
    def __init__(self, content: bytes, length: int | None = None) -> None:
        self.content = content
        self.headers = {"content-length": str(length if length is not None else len(content))}

    def raise_for_status(self) -> None:
        return None

    def iter_bytes(self, size: int) -> Iterator[bytes]:
        for start in range(0, len(self.content), size):
            yield self.content[start : start + size]


def fake_stream(content: bytes, length: int | None = None):
    @contextmanager
    def stream(*args: object, **kwargs: object) -> Iterator[_FakeResponse]:
        yield _FakeResponse(content, length)

    return stream


def test_download_verifies_the_checksum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    content = b"parquet bytes" * 1000
    monkeypatch.setattr(frn.httpx, "stream", fake_stream(content))
    monkeypatch.setattr(frn, "TRAIN_SHA256", hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(frn, "TRAIN_BYTES", len(content))
    progress: list[float] = []
    path = frn.download_train(tmp_path, lambda f, m: progress.append(f))
    assert path.read_bytes() == content
    assert progress[-1] == 1.0
    assert frn.download_train(tmp_path) == path  # already there: no second download


def test_download_with_a_bad_checksum_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(frn.httpx, "stream", fake_stream(b"corrupted"))
    with pytest.raises(frn.DownloadFailed, match="checksum"):
        frn.download_train(tmp_path)
    assert not any(tmp_path.rglob("*.parquet"))
    assert not any(tmp_path.rglob("*.part"))


def test_download_refuses_huge_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(frn.httpx, "stream", fake_stream(b"x", length=600 * 1024**2))
    with pytest.raises(frn.DownloadFailed, match="refused"):
        frn.download_train(tmp_path)


def test_committed_sample_loads(tmp_path: Path) -> None:
    progress: list[float] = []
    ds = ingest.load_sample(
        tmp_path, "freshretailnet", dataset_id="s1", progress=lambda f, m: progress.append(f)
    )
    ds.check()
    assert ds.source == "sample"
    assert ds.frequency == "daily"
    assert ds.competitor_prices is None
    assert ds.own_sales["product_id"].nunique() == 300
    assert len(ds.own_sales) == 27_000
    assert ds.products["category"].nunique() == 6
    assert set(ds.calendar["event"]) == {"qingming_festival", "labour_day", "dragon_boat_festival"}
    caps = ds.capabilities()
    assert caps.has_stock
    assert caps.has_events
    assert not caps.has_competitors
    assert not caps.has_cost
    assert "not Georgian electronics" in ds.notes[0]
    assert "300 of the 50,000" in ds.notes[1]
    units = ds.own_sales["units_sold"]
    assert np.isclose(units, units.round()).mean() > 0.95  # count-like after the rescale
    assert max(progress) < 0.95  # the API's job reports saving at 0.95


def test_units_rescale_turns_the_sample_into_overdispersed_counts(tmp_path: Path) -> None:
    """In the published scale sales vary less than counts can; times 10 they behave like counts.

    For counts Var(Y) >= E(Y); for c*Y the ratio Var/E is multiplied by c. The committed sample
    has a median variance/mean ratio of about 0.2 in the source scale and about 2 after x10.
    """
    ds = ingest.load_sample(tmp_path, "freshretailnet", dataset_id="s1")
    grouped = ds.own_sales.groupby("product_id")["units_sold"]
    ratio_after = (grouped.var() / grouped.mean()).median()
    ratio_before = ratio_after / frn.UNITS_SCALE
    assert ratio_before < 0.5
    assert 1.2 < ratio_after < 4.0


def test_list_samples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (info,) = ingest.list_samples(tmp_path)
    assert info.id == "freshretailnet"
    assert info.redistributable
    assert info.local
    assert info.download_mb is None
    assert "CC BY 4.0" in info.licence
    monkeypatch.setattr(samples, "BUNDLED_SAMPLE_DIR", tmp_path / "nowhere")
    (missing,) = ingest.list_samples(tmp_path)
    assert not missing.local
    assert missing.download_mb == pytest.approx(101.5, abs=0.1)


def test_missing_sample_is_rebuilt_from_the_raw_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = frn_frame([(1, 1, 4), (2, 2, 4), (3, 3, 16), (4, 4, 16)])
    train = frn.raw_train_path(tmp_path / "raw")
    train.parent.mkdir(parents=True)
    raw.to_parquet(train, index=False)
    monkeypatch.setattr(samples, "BUNDLED_SAMPLE_DIR", tmp_path / "nowhere")
    monkeypatch.setattr(frn, "TRAIN_BYTES", train.stat().st_size)  # "already downloaded"
    monkeypatch.setattr(frn, "SAMPLE_CATEGORIES", 2)
    monkeypatch.setattr(frn, "SAMPLE_PER_CATEGORY", 1)
    ds = ingest.load_sample(tmp_path, "freshretailnet", dataset_id="s2")
    assert ds.own_sales["product_id"].nunique() == 2
    assert (tmp_path / "sample" / samples.SAMPLE_FILE).is_file()


def test_unknown_sample() -> None:
    with pytest.raises(NotFound):
        ingest.load_sample(Path("."), "nope", dataset_id="x")


@pytest.mark.slow
def test_committed_sample_is_reproducible_from_the_source(tmp_path: Path) -> None:
    """Needs the network (106 MB) unless data/raw already holds the verified original file."""
    local = frn.raw_train_path(samples.BUNDLED_SAMPLE_DIR.parent / "raw")
    if local.is_file() and frn.sha256_of(local) == frn.TRAIN_SHA256:
        train = local
    else:
        train = frn.download_train(tmp_path / "raw")
    rebuilt = pd.read_parquet(frn.build_sample(train, tmp_path / "rebuilt.parquet"))
    committed = pd.read_parquet(samples.BUNDLED_SAMPLE_DIR / samples.SAMPLE_FILE)
    pd.testing.assert_frame_equal(rebuilt, committed)
