"""Term keys of the forward models: labels, groups, true values and the `Estimate` rows.

Keys follow `contract/examples/get_drivers.json`: `elasticity:<category>`, `cross:<category>`,
`event:<event_key>`, `rho`, `own_low_stock`, `control_function`, `log_theta`, and
`elasticity:all` for the pooled naive model M0.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from pricelab.retail_calendar import event_label
from pricelab.schema import Estimate, SimulationTruth, TermGroup

SHOWN_PREFIXES = ("elasticity:", "cross:", "event:")
SHOWN_TERMS = ("rho", "own_low_stock", "control_function", "log_theta")
"""Terms reported in DriversResult. Day-of-week, seasonality and the missing-competitor flag are
nuisance controls: they are in the models but not shown."""

LIFT_TERMS = ("rho", "own_low_stock")
"""Non-event terms whose coefficient is a log-scale lift (effect_pct is reported)."""


def is_shown(term: str) -> bool:
    return term.startswith(SHOWN_PREFIXES) or term in SHOWN_TERMS


def term_info(term: str) -> tuple[str, TermGroup, str | None]:
    """(label, group, category) of a term key."""
    kind, _, rest = term.partition(":")
    if kind == "elasticity":
        if rest == "all":
            return "Own-price elasticity (all products)", "own_price", None
        return f"Own-price elasticity: {rest}", "own_price", rest
    if kind == "cross":
        return f"Competitor price effect: {rest}", "cross_price", rest
    if kind == "event":
        return event_label(rest), "event", None
    fixed: dict[str, tuple[str, TermGroup]] = {
        "rho": ("Competitors out of stock (share)", "competitor_stockout"),
        "own_low_stock": ("Own stock low (flag)", "own_stock"),
        "control_function": ("Price shock (control function)", "control_function"),
        "log_theta": ("Log dispersion θ", "dispersion"),
        "competitor_price_missing": ("No competitor price (flag)", "other"),
    }
    if term in fixed:
        label, group = fixed[term]
        return label, group, None
    if kind == "dow":
        return f"Day of week: {rest}", "seasonality", None
    if kind == "season":
        category, _, wave = rest.rpartition(":")
        return f"Yearly cycle {wave}: {category}", "seasonality", category
    return term, "other", None


def is_lift(term: str) -> bool:
    return term.startswith("event:") or term in LIFT_TERMS


def true_value(term: str, truth: SimulationTruth | None) -> float | None:
    """The simulator's true value of a term, if it has one."""
    if truth is None:
        return None
    kind, _, rest = term.partition(":")
    if kind == "elasticity":
        return truth.elasticity.get(rest)
    if kind == "cross":
        return truth.cross_elasticity.get(rest)
    if kind == "event":
        return truth.event_lifts.get(rest)
    if term == "rho":
        return truth.competitor_stockout_effect if truth.cross_elasticity else None
    return truth.extra.get(term)


def finite_or_none(value: float) -> float | None:
    return float(value) if value is not None and math.isfinite(value) else None


def make_estimate(
    term: str,
    estimate: float,
    std_error: float | None,
    df: float,
    truth: SimulationTruth | None,
    *,
    level: float = 0.95,
) -> Estimate:
    """An `Estimate` with a t-based interval (df degrees of freedom) and, for lifts, the
    percentage effect 100 (exp(b) - 1) with the interval transformed the same way."""
    label, group, category = term_info(term)
    se = finite_or_none(std_error) if std_error is not None else None
    lo = hi = p_value = None
    if se is not None and se > 0:
        q = float(stats.t.ppf(0.5 + level / 2.0, df))
        lo, hi = estimate - q * se, estimate + q * se
        p_value = float(2.0 * stats.t.sf(abs(estimate / se), df))
    pct = pct_lo = pct_hi = None
    if is_lift(term):
        pct = 100.0 * math.expm1(estimate)
        if lo is not None and hi is not None:
            pct_lo, pct_hi = 100.0 * math.expm1(lo), 100.0 * math.expm1(hi)
    return Estimate(
        term=term,
        label=label,
        group=group,
        category=category,
        estimate=float(estimate),
        std_error=se,
        ci_low=finite_or_none(lo) if lo is not None else None,
        ci_high=finite_or_none(hi) if hi is not None else None,
        p_value=finite_or_none(p_value) if p_value is not None else None,
        effect_pct=finite_or_none(pct) if pct is not None else None,
        effect_pct_ci_low=finite_or_none(pct_lo) if pct_lo is not None else None,
        effect_pct_ci_high=finite_or_none(pct_hi) if pct_hi is not None else None,
        true_value=true_value(term, truth),
    )


def t_quantile(df: np.ndarray | float, level: float = 0.95) -> np.ndarray:
    return np.asarray(stats.t.ppf(0.5 + level / 2.0, df))
