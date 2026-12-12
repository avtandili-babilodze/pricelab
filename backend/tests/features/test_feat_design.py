"""The design matrix: learned definitions, graceful degradation, scenario overrides."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pricelab.errors import InvalidInput
from pricelab.features import FeatureSpec, build_design, derived_features, learn_feature_spec
from pricelab.features.design import term_name
from pricelab.models.demand import scenario_from_history
from pricelab.schema import Dataset, SimulationConfig
from pricelab.sim import simulate_market


@pytest.fixture(scope="module")
def market() -> Dataset:
    return simulate_market(SimulationConfig(n_products=24, n_days=400, seed=5), dataset_id="f")


def learn(dataset: Dataset) -> tuple[pd.DataFrame, FeatureSpec, set[str]]:
    history = scenario_from_history(dataset)
    spec, notices = learn_feature_spec(
        history, dataset.products, dataset.calendar, dataset.frequency
    )
    return history, spec, {n.code for n in notices}


def test_full_data_gives_every_term(market: Dataset) -> None:
    _, spec, codes = learn(market)
    categories = [c.name for c in market.truth.config.categories]
    terms = set(spec.terms)
    assert {f"elasticity:{c}" for c in categories} <= terms
    assert {f"cross:{c}" for c in categories} <= terms
    assert {"rho", "own_low_stock", "event:black_friday", "dow:Sat"} <= terms
    assert {f"season:{c}:sin1" for c in categories} <= terms
    assert "competitor_price_missing" not in terms  # every row has a competitor price
    assert codes == set()


def test_reference_price_is_the_median_list_price(market: Dataset) -> None:
    history, spec, _ = learn(market)
    expected = history.groupby("product_id")["original_price"].median()
    np.testing.assert_allclose(spec.ref_price, expected.loc[list(spec.product_ids)])


def test_no_competitor_data_drops_competitor_terms(market: Dataset) -> None:
    _, spec, codes = learn(replace(market, competitor_prices=None))
    assert not any(t.startswith(("cross:", "rho")) for t in spec.terms)
    assert "no_competitor_data" in codes


def test_no_stock_data_drops_the_low_stock_term(market: Dataset) -> None:
    sales = market.own_sales.drop(columns=["stock_on_hand", "stockout"])
    _, spec, codes = learn(replace(market, own_sales=sales))
    assert "own_low_stock" not in spec.terms
    assert "no_stock_data" in codes


def test_short_history_has_no_yearly_seasonality(market: Dataset) -> None:
    sales = market.own_sales[market.own_sales["date"] < pd.Timestamp("2024-03-31")]
    _, spec, codes = learn(replace(market, own_sales=sales))
    assert not any(t.startswith("season:") for t in spec.terms)
    assert "short_history" in codes
    assert any(t.startswith("dow:") for t in spec.terms)
    history = scenario_from_history(replace(market, own_sales=sales))
    _, notices = learn_feature_spec(history, market.products, market.calendar)
    short = next(n for n in notices if n.code == "short_history")
    days = (history["date"].max() - history["date"].min()).days + 1
    assert short.message.startswith(f"The history covers {days} days, less than a year")


def test_weekly_data_has_no_day_of_week(market: Dataset) -> None:
    sales = market.own_sales.copy()
    sales["date"] = sales["date"] - pd.to_timedelta(sales["date"].dt.day_of_week, unit="D")
    weekly = sales.groupby(["date", "product_id"], as_index=False).agg(
        units_sold=("units_sold", "sum"),
        price=("price", "mean"),
        original_price=("original_price", "max"),
        cost=("cost", "mean"),
    )
    dataset = replace(market, own_sales=weekly, competitor_prices=None, frequency="weekly")
    history, spec, codes = learn(dataset)
    assert not any(t.startswith("dow:") for t in spec.terms)
    assert "no_day_of_week" in codes
    design = build_design(history, spec)
    bf = design.X[:, design.names.index("event:black_friday")]
    assert 0 < bf.max() <= 1.0
    assert np.isclose(bf, 1.0).sum() < np.count_nonzero(bf)  # partial weeks are fractions


def test_terms_without_variation_are_dropped() -> None:
    dataset = simulate_market(
        SimulationConfig(n_products=12, n_days=200, stockout_level="none"), dataset_id="n"
    )
    _, spec, codes = learn(dataset)
    assert "own_low_stock" not in spec.terms  # stock never runs low
    assert "terms_dropped" in codes


def test_unknown_product_is_rejected(market: Dataset) -> None:
    history, spec, _ = learn(market)
    scenario = history.head(3).assign(product_id="NOPE")
    with pytest.raises(InvalidInput, match="NOPE") as caught:
        build_design(scenario, spec)
    assert caught.value.message == (
        "The model was not fitted on product NOPE: it has no data on it."
    )
    many = history.head(7).assign(product_id=[f"X{i}" for i in range(7)])
    with pytest.raises(InvalidInput) as caught:
        build_design(many, spec)
    assert "on products X0, X1, X2, X3, X4 and 2 others: it has no data on them." in str(
        caught.value.message
    )


def test_term_names_read_as_words() -> None:
    assert term_name("elasticity:tvs") == "own-price elasticity (tvs)"
    assert term_name("event:new_year") == "New Year"
    assert term_name("own_low_stock") == "own stock low"
    assert term_name("season:tvs:sin1") == "yearly cycle sin1 (tvs)"


def test_price_override_changes_only_the_own_price_column(market: Dataset) -> None:
    history, spec, _ = learn(market)
    rows = history.head(50)
    base = build_design(rows, spec)
    cheaper = build_design(rows.assign(price=rows["price"] * 0.9), spec)
    changed = np.where(np.any(base.X != cheaper.X, axis=0))[0]
    assert {base.names[j].split(":")[0] for j in changed} == {"elasticity"}
    np.testing.assert_allclose(
        (cheaper.X - base.X)[:, changed].sum(axis=1), np.log(0.9), atol=1e-12
    )


def test_event_override_in_a_scenario(market: Dataset) -> None:
    history, spec, _ = learn(market)
    row = history[history["date"] == pd.Timestamp("2024-03-20")].head(1)
    column = spec.terms.index("event:black_friday")
    assert build_design(row, spec).X[0, column] == 0.0
    forced = row.assign(events=[("black_friday",)])
    assert build_design(forced, spec).X[0, column] == 1.0


def test_future_dates_use_the_extended_calendar(market: Dataset) -> None:
    """Black Friday 2025 is Nov 28; its week starts Nov 25, after the data ends."""
    history, spec, _ = learn(market)
    column = spec.terms.index("event:black_friday")

    def exposure(day: str, events: tuple[str, ...]) -> float:
        row = history.head(1).assign(date=pd.Timestamp(day), events=[events])
        return float(build_design(row, spec).X[0, column])

    assert exposure("2025-11-20", ()) == pytest.approx(1 - 5 / 8)  # build-up from the calendar
    assert exposure("2025-11-24", ()) == pytest.approx(1 - 1 / 8)
    assert exposure("2025-11-25", ("black_friday",)) == 1.0
    assert exposure("2025-11-25", ()) == 0.0  # a scenario may switch the event off


def test_derived_features_table(market: Dataset) -> None:
    history, spec, _ = learn(market)
    table = derived_features(history, spec)
    assert len(table) == len(history)
    depth = 1 - history["price"] / history["original_price"]
    np.testing.assert_allclose(table["discount_depth"], depth.clip(lower=0))
    np.testing.assert_allclose(
        table["competitor_gap"], np.log(history["price"] / history["competitor_price"])
    )
    assert (table["days_to:black_friday"] >= 0).all()
    assert table["day_of_week"].between(0, 6).all()


def test_a_flag_whose_days_never_sold_is_dropped(market: Dataset) -> None:
    """Separation: if nothing sold whenever stock was low, the effect has no finite estimate."""
    sales = market.own_sales.copy()
    history, spec, _ = learn(market)
    design = build_design(history, spec)
    low = design.X[:, design.names.index("own_low_stock")] > 0
    sales.loc[low, "units_sold"] = 0.0
    _, spec, codes = learn(replace(market, own_sales=sales))
    assert "own_low_stock" not in spec.terms
    assert "terms_without_sales" in codes
