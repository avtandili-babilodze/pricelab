# Sample real dataset: FreshRetailNet-50K (300-series extract)

`freshretailnet_300.parquet` is a small extract of **FreshRetailNet-50K**, a public dataset of
fresh-grocery sales with hourly stockout annotations.

| | |
|---|---|
| Source | https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K |
| Data developer | Dingdong-Inc |
| Revision used | `c374e85975c82816c495acfa904cc55ab14a47d3` (file `data/train.parquet`, SHA-256 `6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d`) |
| Licence | [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/legalcode) |
| Paper | Wang Y., Gu J., Long L., Li X., Shen L., Fu Z., Zhou X., Jiang X. (2025). *FreshRetailNet-50K: A Stockout-Annotated Censored Demand Dataset for Latent Demand Recovery and Forecasting in Fresh Retail.* [arXiv:2505.16319](https://arxiv.org/abs/2505.16319) |

CC BY 4.0 allows sharing and adapting the data, including commercially, as long as the source
is credited, the licence is linked and changes are indicated. This file credits the source and
links the licence; the changes are listed below.

## Changes made (what this extract is)

- **Rows:** only 300 of the 50,000 store-product series of the training split (90 days,
  2024-03-28 to 2024-06-25), i.e. 27,000 of 4,500,000 rows. The evaluation split is not
  included.
- **Selection:** a series is eligible when it has all 90 days, a valid price ratio
  (`0 < discount <= 1`) on every day, and at least two different price ratios. From the 6
  product categories (`first_category_id`) with the most eligible series, 50 series each were
  drawn at random (numpy `default_rng(20250508)`).
- **Values:** unchanged. All 19 original columns are kept with their original names and types.

Rebuild it (downloads the original 106 MB file into the git-ignored `data/raw/`, verifies the
checksum and redraws the same 300 series):

```
python scripts/download_sample.py
```

## How PriceLab uses it

`backend/pricelab/ingest/freshretailnet.py` maps the columns to PriceLab's schema:

- one series (store, product) becomes one product, `S<store>-P<product>`;
- units sold = 10 x `sale_amount`. The source normalises quantities and records them in steps
  of 0.1; in that scale they vary less than counts can (variance below the mean), so a count
  model cannot fit them. Times 10, 98% of values are whole numbers. The constant does not
  change elasticities or percentage lifts;
- `discount` is a price ratio (1.0 = full price), so the list price is set to 1.0 and the price
  to the ratio;
- a day with at least one out-of-stock hour between 6:00 and 22:00 is a stockout (its sales are
  a lower bound on demand);
- `holiday_flag` periods that include a weekday become holiday events (the flag also marks
  every weekend, which day-of-week effects already cover);
- there is no competitor data and no unit cost.

**This is fresh-grocery data from China, not electronics from Georgia.** It demonstrates that
the methods run on real data; its numbers say nothing about electronics prices.
