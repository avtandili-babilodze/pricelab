"""The sample real datasets: where they are, and loading one as a `Dataset`.

There is one sample, a 300-series extract of FreshRetailNet-50K. Its licence (CC BY 4.0)
allows redistribution with attribution, so the extract is committed in `data/sample/` together
with a README that credits the source. If it is missing (for example with a custom
`PRICELAB_DATA_DIR`), loading rebuilds it from the original file, downloading that (106 MB,
checksum-verified) into `data/raw/` when needed.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

from pricelab.errors import NotFound
from pricelab.ingest import freshretailnet as frn
from pricelab.progress import ProgressFn, noop_progress, sub_progress
from pricelab.schema import Dataset, SampleInfo
from pricelab.settings import REPO_ROOT
from pricelab.text import number

FRESHRETAILNET_ID = "freshretailnet"
SAMPLE_FILE = "freshretailnet_300.parquet"
BUNDLED_SAMPLE_DIR = REPO_ROOT / "data" / "sample"


def sample_path(data_dir: Path) -> Path | None:
    """The sample file under `data_dir/sample`, else the copy bundled in the repository."""
    for folder in (data_dir / "sample", BUNDLED_SAMPLE_DIR):
        path = folder / SAMPLE_FILE
        if path.is_file():
            return path
    return None


def _freshretailnet_info(data_dir: Path) -> SampleInfo:
    local = sample_path(data_dir) is not None or frn.raw_train_path(data_dir / "raw").is_file()
    return SampleInfo(
        id=FRESHRETAILNET_ID,
        name="FreshRetailNet-50K (300-series sample)",
        description=(
            "Real daily sales of fresh groceries at an online retailer in China, 90 days in 2024: "
            "price ratios (discounts), hourly stockout flags and holidays. 300 store-product "
            "series from the 6 largest categories."
        ),
        source_url=frn.SOURCE_URL,
        licence=frn.LICENCE,
        redistributable=True,
        local=local,
        download_mb=None if local else round(frn.TRAIN_BYTES / 1024**2, 1),
        notes=[
            "No competitor data: the app runs in its no-competitor mode.",
            "No absolute prices: prices are shares of the list price (0.80 = 20% off).",
            "No unit costs: enter a cost by hand for profit and best price.",
            "Real fresh-grocery data from China, not Georgian electronics.",
        ],
    )


def list_samples(data_dir: Path) -> list[SampleInfo]:
    return [_freshretailnet_info(data_dir)]


def ensure_sample_file(data_dir: Path, progress: ProgressFn = noop_progress) -> Path:
    """The sample file, rebuilding it from the original (downloaded if needed) when missing."""
    path = sample_path(data_dir)
    if path is not None:
        return path
    train = frn.download_train(data_dir / "raw", sub_progress(progress, 0.0, 0.6))
    output = data_dir / "sample" / SAMPLE_FILE
    return frn.build_sample(train, output, sub_progress(progress, 0.6, 1.0))


def load_sample(
    data_dir: Path, sample_id: str, *, dataset_id: str, progress: ProgressFn = noop_progress
) -> Dataset:
    if sample_id != FRESHRETAILNET_ID:
        raise NotFound(f"No sample dataset {sample_id!r}.")
    progress(0.0, "Locating the sample")
    path = ensure_sample_file(data_dir, sub_progress(progress, 0.0, 0.7))
    progress(0.7, "Reading the sample")
    raw = pd.read_parquet(path, columns=None)
    progress(0.8, "Adapting it to the PriceLab schema")
    n_series = raw[["store_id", "product_id"]].drop_duplicates().shape[0]
    tables = frn.adapt(
        raw,
        source_note=(
            f"This sample holds {number(n_series)} of the 50,000 store-product series: "
            f"{frn.SAMPLE_PER_CATEGORY} from each of the {frn.SAMPLE_CATEGORIES} largest product "
            "categories, drawn at random among series with all 90 days, a valid price every day "
            "and at least two different prices (a constant price says nothing about price "
            "response)."
        ),
    )
    dataset = Dataset(
        id=dataset_id,
        name=f"FreshRetailNet-50K sample ({number(n_series)} series)",
        source="sample",
        created_at=dt.datetime.now(dt.UTC),
        own_sales=tables.own_sales,
        products=tables.products,
        calendar=tables.calendar,
        competitor_prices=None,
        frequency="daily",
        notes=tables.notes,
        price_unit="share_of_list_price",
    )
    dataset.check()
    progress(0.9, "Sample ready")
    return dataset
