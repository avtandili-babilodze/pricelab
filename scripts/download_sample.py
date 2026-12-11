"""Download FreshRetailNet-50K and (re)build the committed 300-series sample.

    python scripts/download_sample.py            # download if needed, rebuild the sample
    python scripts/download_sample.py --check    # only verify the committed sample

The original training file (106 MB, pinned to one dataset revision and checked against its
SHA-256) goes to `data/raw/freshretailnet/` (git-ignored). The sample goes to
`data/sample/freshretailnet_300.parquet`; see `data/sample/README.md` for the source, licence
and selection rule. The selection is seeded, so rebuilding gives the same 300 series.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from pricelab.ingest import freshretailnet as frn  # noqa: E402
from pricelab.ingest.samples import SAMPLE_FILE  # noqa: E402


def _print_progress(fraction: float, message: str) -> None:
    print(f"\r{100 * fraction:5.1f}%  {message:<40}", end="", flush=True)


def summarise(path: Path) -> None:
    import pandas as pd

    raw = pd.read_parquet(path)
    tables = frn.adapt(raw)
    sales = tables.own_sales
    print(f"{path} ({path.stat().st_size / 1024**2:.2f} MB)")
    print(f"  series: {raw[['store_id', 'product_id']].drop_duplicates().shape[0]}")
    first, last = sales["date"].min(), sales["date"].max()
    print(f"  rows: {len(sales):,}, dates {first:%Y-%m-%d}..{last:%Y-%m-%d}")
    print(f"  categories: {sorted(tables.products['category'].unique())}")
    print(f"  discounted share: {(sales['price'] < sales['original_price']).mean():.3f}")
    print(f"  stockout share: {sales['stockout'].mean():.3f}")
    print(f"  calendar events: {sorted(tables.calendar['event'].unique())}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="only summarise the sample")
    args = parser.parse_args()
    output = REPO_ROOT / "data" / "sample" / SAMPLE_FILE
    if not args.check:
        train = frn.download_train(REPO_ROOT / "data" / "raw", _print_progress)
        print(f"\noriginal file: {train} (SHA-256 verified)")
        frn.build_sample(train, output, _print_progress)
        print()
    summarise(output)


if __name__ == "__main__":
    main()
