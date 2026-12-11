"""Test helpers for the accuracy backtest: a synthetic negative-binomial market and a stand-in
GLM that is correctly specified for it.

The market (one shop, no endogeneity, known parameters):

    log μ_it = α_i + dow_d(t) + ε·log(p_it / p̄_i) + h·promo_t
    D_it ~ NB(mean μ_it, size θ),   sales_it = min(D_it, S_it)

Prices are cut at random (independently of demand), so the elasticity is identified. Stock is
ample (`AMPLE_STOCK` units) except on a random share `tight_share` of product-days, where it is
drawn around expected demand so that stockouts happen. Tight days are chosen independently of
demand, so a model fitted on the ample days only is fitted on a random subsample: unbiased.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import statsmodels.api as sm

from pricelab.errors import InvalidInput
from pricelab.models.demand import scenario_from_history
from pricelab.progress import ProgressFn
from pricelab.schema import Dataset, ModelId

DOW_EFFECTS = np.array([0.0, -0.05, -0.05, 0.0, 0.1, 0.3, 0.2])
PROMO = "promo_week"
AMPLE_STOCK = 1000.0


@dataclass
class NBMarket:
    dataset: Dataset
    true_mu: np.ndarray
    """Expected demand per own_sales row (the oracle forecast)."""
    theta: float
    elasticity: float
    promo_lift: float


def make_nb_market(
    *,
    seed: int = 7,
    n_products: int = 20,
    n_days: int = 420,
    theta: float = 4.0,
    elasticity: float = -2.0,
    promo_lift: float = 0.6,
    tight_share: float = 0.0,
    with_stock: bool = True,
    with_competitors: bool = False,
) -> NBMarket:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    products = [f"p{i:02d}" for i in range(n_products)]
    alpha = rng.uniform(np.log(1.5), np.log(12.0), n_products)
    list_price = rng.uniform(50.0, 500.0, n_products)

    # Promotion weeks: 7-day blocks starting every 5 to 8 weeks.
    promo = np.zeros(n_days, dtype=bool)
    start = int(rng.integers(10, 30))
    while start < n_days:
        promo[start : start + 7] = True
        start += int(rng.integers(35, 57))

    day_idx, prod_idx = np.meshgrid(np.arange(n_days), np.arange(n_products), indexing="ij")
    day_idx, prod_idx = day_idx.ravel(), prod_idx.ravel()
    discounted = rng.random(len(day_idx)) < 0.25
    depth = np.where(discounted, rng.uniform(0.05, 0.3, len(day_idx)), 0.0)
    price = list_price[prod_idx] * (1.0 - depth)
    log_mu = (
        alpha[prod_idx]
        + DOW_EFFECTS[dates.day_of_week.to_numpy()[day_idx]]
        + elasticity * np.log(1.0 - depth)
        + promo_lift * promo[day_idx]
    )
    mu = np.exp(log_mu)
    demand = rng.negative_binomial(theta, theta / (theta + mu)).astype(float)

    tight = rng.random(len(day_idx)) < tight_share
    stock = np.where(tight, np.floor(mu * rng.uniform(0.3, 1.2, len(day_idx))), AMPLE_STOCK)
    sales = np.minimum(demand, stock)

    own_sales = pd.DataFrame(
        {
            "date": dates[day_idx],
            "product_id": pd.Series(np.array(products)[prod_idx], dtype="str"),
            "units_sold": sales,
            "price": price,
            "original_price": list_price[prod_idx],
        }
    )
    if with_stock:
        own_sales["stock_on_hand"] = stock
    calendar = pd.DataFrame(
        {
            "date": dates[promo],
            "event": pd.Series([PROMO] * int(promo.sum()), dtype="str"),
            "kind": pd.Series(["retail"] * int(promo.sum()), dtype="str"),
        }
    )
    competitors = None
    if with_competitors:
        competitors = pd.DataFrame(
            {
                "date": dates[day_idx],
                "competitor": pd.Series(["Rival"] * len(day_idx), dtype="str"),
                "product_id": own_sales["product_id"],
                "price": list_price[prod_idx] * rng.uniform(0.85, 1.1, len(day_idx)),
                "original_price": list_price[prod_idx],
                "in_stock": rng.random(len(day_idx)) < 0.9,
            }
        )
    dataset = Dataset(
        id="nbtest",
        name="Synthetic NB market",
        source="upload",
        created_at=datetime(2025, 1, 1, tzinfo=UTC),
        own_sales=own_sales,
        products=pd.DataFrame(
            {
                "product_id": pd.Series(products, dtype="str"),
                "category": pd.Series(
                    ["A", "B"] * (n_products // 2) + ["A"] * (n_products % 2), dtype="str"
                ),
            }
        ),
        calendar=calendar,
        competitor_prices=competitors,
    )
    return NBMarket(dataset, mu, theta, elasticity, promo_lift)


class NBGlmStandIn:
    """A negative-binomial GLM (statsmodels NB2) with the market's exact design.

    Design: one dummy per product (no intercept), Tuesday..Sunday dummies, log relative price
    log(p / p̄_i) with p̄_i the product's median list price, and the promotion indicator.
    """

    def __init__(self, model_id: ModelId = "M1") -> None:
        self.model_id: ModelId = model_id
        self.param_names: list[str] = []
        self.params = np.empty(0)
        self.cov = np.empty((0, 0))
        self.dispersion: float | None = None
        self.products: list[str] = []
        self.reference: dict[str, float] = {}

    def design(self, scenario: pd.DataFrame) -> np.ndarray:
        product = scenario["product_id"].astype(str)
        unknown = set(product) - set(self.products)
        if unknown:
            raise InvalidInput(f"unknown products {sorted(unknown)}")
        codes = pd.Categorical(product, categories=self.products).codes
        dummies = np.zeros((len(scenario), len(self.products)))
        dummies[np.arange(len(scenario)), codes] = 1.0
        dow = scenario["date"].dt.day_of_week.to_numpy()
        dow_dummies = (dow[:, None] == np.arange(1, 7)[None, :]).astype(float)
        reference = product.map(self.reference).to_numpy(dtype=float)
        log_rel = np.log(scenario["price"].to_numpy(dtype=float) / reference)
        promo = np.array([PROMO in events for events in scenario["events"]], dtype=float)
        return np.column_stack([dummies, dow_dummies, log_rel, promo])

    def fit(self, train: Dataset) -> NBGlmStandIn:
        table = scenario_from_history(train)
        # Fit on ample-stock days only: they were chosen at random, so this is unbiased, while
        # dropping *stockout* days would select on high demand.
        table = table.loc[~(table["stock_on_hand"] < AMPLE_STOCK)]
        self.products = sorted(table["product_id"].unique())
        self.reference = table.groupby("product_id")["original_price"].median().to_dict()
        x = self.design(table)
        y = table["units_sold"].to_numpy(dtype=float)
        result = sm.NegativeBinomial(y, x, loglike_method="nb2").fit(
            method="newton", maxiter=100, disp=0
        )
        k = x.shape[1]
        self.params = np.asarray(result.params[:k])
        self.cov = np.asarray(result.cov_params())[:k, :k]
        self.dispersion = float(1.0 / result.params[k])
        self.param_names = [
            *(f"product:{p}" for p in self.products),
            *(f"dow:{d}" for d in range(1, 7)),
            "log_rel_price",
            "promo",
        ]
        return self

    def predict_mean(self, scenario: pd.DataFrame, params: np.ndarray | None = None) -> np.ndarray:
        x = self.design(scenario)
        beta = self.params if params is None else np.asarray(params)
        return np.exp(x @ beta) if beta.ndim == 1 else np.exp(beta @ x.T)

    def elasticity(self, product_id: str, params: np.ndarray | None = None) -> np.ndarray:
        beta = self.params if params is None else np.asarray(params)
        return np.asarray(beta[..., len(self.products) + 6])

    def draw_params(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.multivariate_normal(self.params, self.cov, size=n)


def fit_standin(train: Dataset, model_id: ModelId, progress: ProgressFn) -> NBGlmStandIn:
    """A `GlmFitter` that fits the stand-in (and reports progress like the real one)."""
    progress(0.0, "fitting stand-in")
    model = NBGlmStandIn(model_id).fit(train)
    progress(1.0, "fitted")
    return model


class OracleModel:
    """A 'model' that knows the true expected demand of every own_sales row (no uncertainty)."""

    def __init__(self, market: NBMarket) -> None:
        sales = market.dataset.own_sales
        self.model_id: ModelId = "M1"
        self.param_names = ["none"]
        self.params = np.zeros(1)
        self.cov = np.zeros((1, 1))
        self.dispersion: float | None = market.theta
        self._mu = pd.Series(
            market.true_mu,
            index=pd.MultiIndex.from_arrays([sales["date"], sales["product_id"].astype(str)]),
        )

    def predict_mean(self, scenario: pd.DataFrame, params: np.ndarray | None = None) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays([scenario["date"], scenario["product_id"].astype(str)])
        mu = self._mu.reindex(keys).to_numpy()
        if params is not None and np.ndim(params) == 2:
            return np.tile(mu, (len(params), 1))
        return mu

    def elasticity(self, product_id: str, params: np.ndarray | None = None) -> np.ndarray:
        return np.asarray(-2.0)

    def draw_params(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return np.zeros((n, 1))
