"""What drives competitor discount depth: a fixed-effects regression with clustered errors.

Unit: competitor k, product i, week w (see `panel.product_weeks`). Model:

    depth_kiw = a_ki + Σ_j β_j·x_j,kiw + e_kiw

with a fixed effect a_ki per competitor-product pair (its usual depth level) and regressors

    weeks_to_event         weeks to the next retail event at the week's start, capped at 8
    event_active           share of the week inside a retail event
    event_last_week        share of the *previous* week inside a retail event
    pre_event:<k>          share of the week in the 14 days before an event, one slope per
                           competitor: *leaders* discount ahead of events
    rivals_discount_lag:<k> other competitors' mean depth on the product last week, one slope
                           per competitor: *followers* copy others with a lag
    own_discount_lag       the competitor's own mean depth on the product last week
    our_discount_lag       our own mean depth on the product last week
    stock_signal           the competitor's out-of-stock share for the product last week
    weeks_since_discount   weeks since their last discounted week of the product, capped at 26
    season_q2..q4          quarter of the year (January-March is the baseline)

All regressors are lagged or known in advance (the calendar), so none is set *after* the
discount it explains.

Two controls are there to keep the lagged effects honest. Both were found necessary on
simulated markets, whose competitors by construction ignore our prices and their own stock,
and whose leaders do not copy anyone (numbers: ten default 200-product markets, 20% threshold):

- `event_last_week`. Shops discount *during* events, so in the week after an event our lagged
  depth is high while the competitors' campaigns have ended, and in the event week it is the
  reverse. Without this control our_discount_lag picked up that calendar pattern: −0.034 to
  −0.011 (mean −0.021), significant in four of ten, where the truth is 0. With both controls:
  −0.013 to +0.004 (mean −0.006), significant in two; a 20% discount of ours would move their
  depth by about 0.1 percentage points.
- `own_discount_lag`. Campaigns last more than a week, so a leader's depth this week is
  predicted by everyone's depth last week, its own included, without any copying. Controlling
  for its own last week, rivals_discount_lag:<k> measures the reaction to rivals *beyond* the
  competitor's own persistence (Granger's idea of "predicts beyond its own past"). Without it
  a leader's reaction was significant in 19 of 20 leader-market cases, with it in 2 of 20;
  the followers' stays clearly positive. Predictability is still not proof of copying: two
  leaders with different lead times predict each other through the shared calendar.

With fixed effects and a lagged outcome the estimates carry the Nickell (1981) bias of order
1/T: about −(1 + ρ)/(T − 1) ≈ −0.014 on own_discount_lag for its value ρ ≈ 0.4 and T ≈ 100
weeks per pair, and less on the others.

Why OLS on depth (a linear model for E[depth | x]) rather than a fractional logit or a Tobit:
each β is directly "change in average depth, as a fraction of the price"; with clustered errors
the inference needs no distributional assumption. A Tobit would assume a normal latent depth,
which campaign-style discounting (most weeks exactly 0, then a block of 10-25%) is not; a
fractional logit respects the [0, 1] bounds but its coefficients need marginal effects to be
read. The price is that fitted values can leave [0, 1]; for average effects that does not
matter. The fixed effects are absorbed by demeaning within each pair (Frisch-Waugh-Lovell).

Standard errors are two-way cluster-robust (Cameron, Gelbach and Miller 2011): errors may be
correlated within a pair over time (persistent pricing habits) and within a week across all
pairs (a market-wide campaign). With X the demeaned regressors, residuals e, and clusters g:

    V_G = c_G · (X'X)⁻¹ [Σ_g (X_g'e_g)(X_g'e_g)'] (X'X)⁻¹,   c_G = G/(G−1) · (N−1)/(N−K)
    V   = V_pair + V_week − V_pair∩week

(negative eigenvalues of V, possible in finite samples, are set to 0). Intervals and p-values
use the t distribution with min(G_pair, G_week) − 1 degrees of freedom, the usual
small-cluster correction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from pricelab.schema import Estimate, Notice
from pricelab.text import listing

MAX_WEEKS_SINCE = 26.0
_MIN_STD = 1e-9


@dataclass(frozen=True)
class RegressionFit:
    names: list[str]
    params: np.ndarray
    cov: np.ndarray
    df: int
    n_obs: int
    n_pairs: int
    n_weeks: int


def cluster_covariance(x: np.ndarray, resid: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """CR1 cluster-robust covariance of OLS coefficients, one-way or two-way (docstring above).

    `groups` holds one integer label array (one-way) or two (two-way); for two-way the
    intersection clusters are formed internally.
    """
    n, k = x.shape
    bread = np.linalg.inv(x.T @ x)

    def one_way(labels: np.ndarray) -> np.ndarray:
        codes, n_groups = _codes(labels)
        scores = np.zeros((n_groups, k))
        np.add.at(scores, codes, x * resid[:, None])
        factor = n_groups / max(n_groups - 1, 1) * (n - 1) / max(n - k, 1)
        return factor * bread @ (scores.T @ scores) @ bread

    if len(groups) == 1:
        return one_way(groups[0])
    if len(groups) != 2:
        raise ValueError("one-way or two-way clustering only")
    first, second = (_codes(g)[0] for g in groups)
    both = first.astype(np.int64) * (int(second.max()) + 1) + second
    cov = one_way(first) + one_way(second) - one_way(both)
    values, vectors = np.linalg.eigh((cov + cov.T) / 2.0)
    return (vectors * np.clip(values, 0.0, None)) @ vectors.T


def _codes(labels: np.ndarray) -> tuple[np.ndarray, int]:
    codes, uniques = pd.factorize(pd.Series(labels), sort=True)
    return codes, len(uniques)


def _wide(panel: pd.DataFrame, column: str) -> pd.DataFrame:
    """weeks × (competitor, product) table of one column, on the full week range."""
    wide = panel.pivot_table(
        index="week", columns=["competitor", "product_id"], values=column, aggfunc="mean"
    )
    return wide.reindex(range(int(panel["week"].min()), int(panel["week"].max()) + 1))


def _rivals_depth(depth: pd.DataFrame) -> pd.DataFrame:
    """Mean depth of the *other* competitors on the same product, same week."""
    by_product = depth.T.groupby(level="product_id")
    total = by_product.transform("sum").T
    listed = by_product.transform("count").T
    own_listed = depth.notna().astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (total - depth.fillna(0.0)) / (listed - own_listed)


def _weeks_since_discount(discounted: pd.DataFrame) -> pd.DataFrame:
    """Weeks since the last discounted week strictly before each week, capped at 26."""
    weeks = pd.DataFrame(
        np.repeat(discounted.index.to_numpy()[:, None], discounted.shape[1], axis=1),
        index=discounted.index,
        columns=discounted.columns,
    )
    last = weeks.where(discounted == 1.0).ffill().shift(1)
    return (weeks - last).fillna(MAX_WEEKS_SINCE).clip(upper=MAX_WEEKS_SINCE)


def regression_table(panel: pd.DataFrame, week_features: pd.DataFrame) -> pd.DataFrame:
    """One row per observed (competitor, product, week) with the outcome and all regressors.

    `week_features` is indexed by week number with `weeks_to_event`, `event_share`,
    `pre_event_share` and `quarter`.
    """
    depth = _wide(panel, "depth")
    lagged = {
        "rivals_discount_lag": _rivals_depth(depth).shift(1),
        "own_discount_lag": depth.shift(1),
        "our_discount_lag": _wide(panel, "our_depth").shift(1),
        "stock_signal": _wide(panel, "out_of_stock").shift(1),
        "weeks_since_discount": _weeks_since_discount(_wide(panel, "discounted")),
    }
    long = depth.stack(level=["competitor", "product_id"], future_stack=True).rename("depth")
    table = long.to_frame()
    for name, wide in lagged.items():
        table[name] = wide.stack(level=["competitor", "product_id"], future_stack=True)
    table = table.reset_index()
    calendar = week_features.reindex(table["week"].to_numpy())
    for column in ("weeks_to_event", "event_share", "pre_event_share", "quarter"):
        table[column] = calendar[column].to_numpy()
    previous = week_features["event_share"].reindex(table["week"].to_numpy() - 1)
    table["event_last_week"] = previous.fillna(0.0).to_numpy()
    # Our depth is unknown when we did not sell the product that week: treat as no discount.
    table["our_discount_lag"] = table["our_discount_lag"].fillna(0.0)
    # Their own lags are unknown when they did not list the product last week: drop the row.
    observed = ["depth", "own_discount_lag", "stock_signal"]
    return table.dropna(subset=observed).reset_index(drop=True)


def _design(table: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, tuple[str, str]]]:
    """Regressor columns and, per column, its (label, competitor or '')."""
    competitors = sorted(table["competitor"].unique())
    columns: dict[str, np.ndarray] = {}
    labels: dict[str, tuple[str, str]] = {}

    def add(name: str, values: np.ndarray, label: str, competitor: str = "") -> None:
        columns[name] = np.asarray(values, dtype=float)
        labels[name] = (label, competitor)

    add("weeks_to_event", table["weeks_to_event"], "Weeks to the next retail event (capped at 8)")
    add("event_active", table["event_share"], "During a retail event (share of the week)")
    add(
        "event_last_week",
        table["event_last_week"],
        "A retail event last week (share of last week)",
    )
    is_k = {k: (table["competitor"] == k).to_numpy(dtype=float) for k in competitors}
    for k in competitors:
        add(
            f"pre_event:{k}",
            is_k[k] * table["pre_event_share"],
            f"Two weeks before an event: {k}",
            k,
        )
    rivals = table["rivals_discount_lag"]
    if rivals.notna().any():
        for k in competitors:
            add(
                f"rivals_discount_lag:{k}",
                is_k[k] * rivals.fillna(0.0),
                f"Rivals' discount depth last week: {k}",
                k,
            )
    add("own_discount_lag", table["own_discount_lag"], "Their own discount depth last week")
    add("our_discount_lag", table["our_discount_lag"], "Our discount depth last week")
    add("stock_signal", table["stock_signal"], "Their out-of-stock share last week")
    add(
        "weeks_since_discount",
        table["weeks_since_discount"],
        "Weeks since their last discount (capped at 26)",
    )
    quarter_labels = {2: "April-June", 3: "July-September", 4: "October-December"}
    for q, months in quarter_labels.items():
        add(f"season_q{q}", (table["quarter"] == q).to_numpy(), f"Season: {months}")
    return pd.DataFrame(columns), labels


def fit_depth_regression(
    table: pd.DataFrame,
) -> tuple[RegressionFit, dict[str, tuple[str, str]], list[str]]:
    """Within-pair OLS with two-way clustered covariance. Returns the fit, the labels of the
    kept regressors and the labels of regressors dropped for having no variation."""
    design, labels = _design(table)
    pair = table["competitor"].astype(str) + "\x1f" + table["product_id"].astype(str)
    demeaned = design - design.groupby(pair.to_numpy()).transform("mean")
    y = table["depth"].to_numpy(dtype=float)
    y_dm = y - pd.Series(y).groupby(pair.to_numpy()).transform("mean").to_numpy()
    spread = demeaned.std().to_numpy()
    keep = [c for c, s in zip(demeaned.columns, spread, strict=True) if s > _MIN_STD]
    dropped = [c for c in demeaned.columns if c not in keep]
    x = demeaned[keep].to_numpy()
    params, *_ = np.linalg.lstsq(x, y_dm, rcond=None)
    resid = y_dm - x @ params
    pair_codes, n_pairs = _codes(pair.to_numpy())
    week_codes, n_weeks = _codes(table["week"].to_numpy())
    cov = cluster_covariance(x, resid, [pair_codes, week_codes])
    fit = RegressionFit(
        names=keep,
        params=params,
        cov=cov,
        df=max(min(n_pairs, n_weeks) - 1, 1),
        n_obs=len(y),
        n_pairs=n_pairs,
        n_weeks=n_weeks,
    )
    return fit, {name: labels[name] for name in keep}, [labels[name][0] for name in dropped]


def estimates(fit: RegressionFit, labels: dict[str, tuple[str, str]]) -> list[Estimate]:
    """Coefficient table as API estimates with 95% t-intervals and two-sided p-values."""
    critical = float(stats.t.ppf(0.975, fit.df))
    rows = []
    for j, name in enumerate(fit.names):
        beta = float(fit.params[j])
        se = float(np.sqrt(max(fit.cov[j, j], 0.0)))
        p_value = float(2.0 * stats.t.sf(abs(beta) / se, fit.df)) if se > 0 else None
        rows.append(
            Estimate(
                term=name,
                label=labels[name][0],
                group="competitor_behaviour",
                estimate=beta,
                std_error=se if se > 0 else None,
                ci_low=beta - critical * se if se > 0 else None,
                ci_high=beta + critical * se if se > 0 else None,
                p_value=p_value,
            )
        )
    return rows


def explain_discount_depth(
    panel: pd.DataFrame, week_features: pd.DataFrame
) -> tuple[list[Estimate], RegressionFit | None, list[Notice]]:
    """Fit the regression of the module docstring and return its estimates and notices."""
    table = regression_table(panel, week_features)
    notices: list[Notice] = []
    if len(table) < 50 or table["depth"].std() <= _MIN_STD:
        notices.append(
            Notice(
                level="warning",
                code="drivers_not_estimable",
                message="Too little variation in competitor discounts to explain their depth.",
            )
        )
        return [], None, notices
    fit, labels, dropped = fit_depth_regression(table)
    if dropped:
        notices.append(
            Notice(
                level="info",
                code="drivers_dropped_terms",
                message="Left out of the discount-depth regression because they do not vary in "
                f"the data: {listing(dropped)}.",
            )
        )
    return estimates(fit, labels), fit, notices
