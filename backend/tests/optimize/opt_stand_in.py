"""A stand-in demand model with known parameters, and synthetic datasets to run it on.

The model is a constant-elasticity negative-binomial model, the textbook case whose optimum has
the closed form c·ε/(1+ε):

    log μ = α_i + ε_c · log(p / p_ref,i) + Σ_e h_e · 1{event e} + κ · log(q / p_ref,i)
            + ρ · competitor_out_of_stock_share

with q the cheapest competitor price (the competitor terms are 0 when there is no competitor
data). It implements the `DemandModel` protocol of `pricelab.models.demand`, so the optimiser
can be tested without the real forward models.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from pricelab.errors import InvalidInput
from pricelab.models.forward import DriversFit
from pricelab.retail_calendar import build_calendar
from pricelab.schema import Dataset, DriversResult, Frequency, ModelFit, ModelId

EVENT_KEYS: tuple[str, ...] = ("new_year", "pre_new_year", "black_friday")


class StandInModel:
    """Constant-elasticity NB demand with known parameters and a chosen covariance."""

    def __init__(
        self,
        product_ids: Sequence[str],
        categories: Sequence[str],
        ref_prices: Sequence[float],
        *,
        alpha: float | Sequence[float] = np.log(3.0),
        elasticity: float | dict[str, float] = -2.0,
        event_lift: float = 0.4,
        cross: float = 0.5,
        rho: float = 0.3,
        dispersion: float | None = 4.0,
        cov_scale: float = 1.0,
        model_id: ModelId = "M2",
    ) -> None:
        self.model_id = model_id
        self.product_ids = list(product_ids)
        self._index = {pid: i for i, pid in enumerate(self.product_ids)}
        self.categories = sorted(set(categories))
        self._category_of = np.array([self.categories.index(c) for c in categories])
        self.ref_prices = np.asarray(ref_prices, dtype=float)
        n_prod, n_cat = len(self.product_ids), len(self.categories)

        alphas = np.broadcast_to(np.asarray(alpha, dtype=float), (n_prod,))
        if isinstance(elasticity, dict):
            eps = np.array([elasticity[c] for c in self.categories], dtype=float)
        else:
            eps = np.full(n_cat, float(elasticity))
        self.param_names = (
            [f"alpha:{p}" for p in self.product_ids]
            + [f"elasticity:{c}" for c in self.categories]
            + [f"event:{e}" for e in EVENT_KEYS]
            + ["cross", "rho"]
        )
        self.params = np.concatenate(
            [alphas, eps, np.full(len(EVENT_KEYS), event_lift), [cross, rho]]
        )
        sd = np.concatenate(
            [
                np.full(n_prod, 0.08),
                np.full(n_cat, 0.10),
                np.full(len(EVENT_KEYS), 0.05),
                [0.05, 0.05],
            ]
        )
        self.cov = np.diag((sd**2) * cov_scale)
        self.dispersion = dispersion
        self._n_prod, self._n_cat = n_prod, n_cat

    # -- slices of the parameter vector
    def _split(self, params: np.ndarray) -> tuple[np.ndarray, ...]:
        a = self._n_prod
        b = a + self._n_cat
        c = b + len(EVENT_KEYS)
        return (
            params[..., :a],
            params[..., a:b],
            params[..., b:c],
            params[..., c],
            params[..., c + 1],
        )

    def predict_mean(self, scenario: pd.DataFrame, params: np.ndarray | None = None) -> np.ndarray:
        pids = scenario["product_id"].astype("str").to_numpy()
        unknown = set(pids) - set(self._index)
        if unknown:
            raise InvalidInput(f"product(s) not in the model: {sorted(unknown)}")
        idx = np.array([self._index[p] for p in pids], dtype=int)
        theta = self.params if params is None else np.asarray(params, dtype=float)
        alpha, eps, lifts, cross, rho = self._split(theta)
        ref = self.ref_prices[idx]
        log_rel = np.log(scenario["price"].to_numpy(dtype=float) / ref)
        comp = scenario["competitor_price"].to_numpy(dtype=float)
        log_comp = np.nan_to_num(np.log(comp / ref), nan=0.0)
        share = np.nan_to_num(scenario["competitor_out_of_stock_share"].to_numpy(dtype=float))
        active = np.array(
            [[key in events for key in EVENT_KEYS] for events in scenario["events"]], dtype=float
        ).reshape(len(scenario), len(EVENT_KEYS))
        cat = self._category_of[idx]
        eta = (
            alpha[..., idx]
            + eps[..., cat] * log_rel
            + lifts @ active.T
            + cross[..., None] * log_comp
            + rho[..., None] * share
        )
        with np.errstate(over="ignore"):  # stress tests use absurd draws on purpose
            return np.exp(eta)

    def elasticity(self, product_id: str, params: np.ndarray | None = None) -> np.ndarray:
        if product_id not in self._index:
            raise InvalidInput(f"product {product_id!r} not in the model")
        theta = self.params if params is None else np.asarray(params, dtype=float)
        return self._split(theta)[1][..., self._category_of[self._index[product_id]]]

    def draw_params(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.multivariate_normal(self.params, self.cov, size=n)


def make_fit(*models: StandInModel, dataset_id: str = "opt-test") -> DriversFit:
    """A `DriversFit` whose primary model is the first model given."""
    result = DriversResult(
        dataset_id=dataset_id,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        is_simulated=True,
        primary_model_id=models[0].model_id,
        models=[
            ModelFit(model_id=m.model_id, name="Stand-in", method="Known parameters", status="ok")
            for m in models
        ],
    )
    return DriversFit(result=result, models={m.model_id: m for m in models})


def make_dataset(
    n_products: int = 6,
    n_days: int = 120,
    *,
    start: date = date(2025, 9, 1),
    seed: int = 0,
    with_stock: bool = True,
    with_cost: bool = True,
    with_competitors: bool = True,
    frequency: Frequency = "daily",
    categories: Sequence[str] = ("tvs", "phones"),
    dataset_id: str = "opt-test",
) -> Dataset:
    """A small synthetic dataset; prices vary by ±25% around each product's list price."""
    rng = np.random.default_rng(seed)
    step = 7 if frequency == "weekly" else 1
    dates = pd.date_range(pd.Timestamp(start), periods=n_days, freq=f"{step}D").astype(
        "datetime64[ns]"
    )
    pids = [f"P{i:03d}" for i in range(n_products)]
    ref = rng.uniform(100.0, 1000.0, n_products).round(2)
    n_rows = n_products * n_days
    pid_col = np.repeat(pids, n_days)
    ref_col = np.repeat(ref, n_days)
    discounted = rng.random(n_rows) < 0.3
    price = ref_col * np.where(discounted, 1.0 - rng.uniform(0.05, 0.25, n_rows), 1.0)
    sales = pd.DataFrame(
        {
            "date": np.tile(dates.to_numpy(), n_products),
            "product_id": pd.array(pid_col, dtype="str"),
            "units_sold": rng.poisson(3.0, n_rows).astype(float),
            "price": price.round(2),
            "original_price": ref_col,
        }
    )
    if with_stock:
        sales["stock_on_hand"] = rng.integers(20, 80, n_rows).astype(float)
    products = pd.DataFrame(
        {
            "product_id": pd.array(pids, dtype="str"),
            "category": pd.array(
                [categories[i % len(categories)] for i in range(n_products)], dtype="str"
            ),
            "name": pd.array([f"Product {i}" for i in range(n_products)], dtype="str"),
        }
    )
    if with_cost:
        products["unit_cost"] = (ref * 0.6).round(2)
    competitors = None
    if with_competitors:
        comp_rows = 2 * n_rows
        competitors = pd.DataFrame(
            {
                "date": np.tile(sales["date"].to_numpy(), 2),
                "competitor": pd.array(np.repeat(["A", "B"], n_rows), dtype="str"),
                "product_id": pd.array(np.tile(pid_col, 2), dtype="str"),
                "price": (np.tile(ref_col, 2) * rng.uniform(0.9, 1.1, comp_rows)).round(2),
                "original_price": np.tile(ref_col, 2),
                "in_stock": rng.random(comp_rows) < 0.85,
            }
        )
    calendar = build_calendar(dates[0].date(), dates[-1].date())
    return Dataset(
        id=dataset_id,
        name="synthetic",
        source="simulated",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        own_sales=sales,
        products=products,
        calendar=calendar,
        competitor_prices=competitors,
        frequency=frequency,
    )


def model_for(dataset: Dataset, **kwargs: object) -> StandInModel:
    """A stand-in model covering every product of `dataset`, referenced at its list prices."""
    products = dataset.products.sort_values("product_id")
    ref = dataset.own_sales.groupby("product_id")["original_price"].first()
    return StandInModel(
        products["product_id"].astype("str").tolist(),
        products["category"].astype("str").tolist(),
        ref.loc[products["product_id"]].to_numpy(),
        **kwargs,  # type: ignore[arg-type]
    )
