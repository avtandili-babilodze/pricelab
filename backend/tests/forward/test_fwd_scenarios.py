"""Each model behaves as theory says in the scenario built to fool it (one market, fixed seed).

The Monte Carlo study (tests/montecarlo) checks the same claims over many markets; here a
single moderate market (120 products x 365 days) must already show them.
"""

from __future__ import annotations

import numpy as np

from pricelab.models.forward import DriversFit
from pricelab.schema import Dataset, Estimate


def estimates(fit: DriversFit, model_id: str) -> dict[str, Estimate]:
    model = next(m for m in fit.result.models if m.model_id == model_id)
    assert model.status == "ok", model.status_reason
    return {e.term: e for e in model.estimates}


def elasticities(fit: DriversFit, model_id: str) -> list[Estimate]:
    return [e for t, e in estimates(fit, model_id).items() if t.startswith("elasticity:")]


def covers(e: Estimate) -> bool:
    assert e.true_value is not None
    assert e.ci_low is not None
    assert e.ci_high is not None
    return e.ci_low <= e.true_value <= e.ci_high


def mean_relative_error(rows: list[Estimate]) -> float:
    return float(np.mean([abs(e.estimate - e.true_value) / abs(e.true_value) for e in rows]))


# --------------------------------------------------------------------------- censoring


def test_m2_recovers_the_truth_under_censoring(censoring_fit: DriversFit) -> None:
    rows = elasticities(censoring_fit, "M2")
    assert sum(covers(e) for e in rows) >= 5
    assert mean_relative_error(rows) < 0.10
    found = estimates(censoring_fit, "M2")
    assert covers(found["event:black_friday"])
    assert covers(found["own_low_stock"])


def test_m1_is_fooled_by_stockouts(censoring_fit: DriversFit) -> None:
    """Sold-out days look like weak demand: M1 shrinks the Black Friday lift and invents a
    negative effect of low stock (the true effect is zero)."""
    found = estimates(censoring_fit, "M1")
    bf = found["event:black_friday"]
    assert bf.ci_high < bf.true_value
    assert found["own_low_stock"].ci_high < 0.0


def test_m3_and_m4_also_cover_under_censoring(censoring_fit: DriversFit) -> None:
    for model_id in ("M3", "M4"):
        rows = elasticities(censoring_fit, model_id)
        assert sum(covers(e) for e in rows) >= 5, model_id


def test_m0_is_far_off(censoring_market: Dataset, censoring_fit: DriversFit) -> None:
    pooled = estimates(censoring_fit, "M0")["elasticity:all"].estimate
    for truth in censoring_market.truth.elasticity.values():
        assert abs(pooled - truth) / abs(truth) > 0.5


# --------------------------------------------------------------------------- endogeneity


def test_m4_recovers_the_truth_under_endogeneity(endogeneity_fit: DriversFit) -> None:
    rows = elasticities(endogeneity_fit, "M4")
    assert sum(covers(e) for e in rows) >= 5
    assert mean_relative_error(rows) < 0.10
    cf = estimates(endogeneity_fit, "M4")["control_function"]
    assert cf.ci_low > 0.0  # the shop priced up when demand was strong


def test_models_without_the_instrument_are_attenuated(endogeneity_fit: DriversFit) -> None:
    for model_id in ("M1", "M2", "M3"):
        rows = elasticities(endogeneity_fit, model_id)
        bias = np.mean([e.estimate - e.true_value for e in rows])
        assert bias > 0.15, model_id  # pulled toward zero
        assert sum(covers(e) for e in rows) <= 3, model_id


def test_without_stockouts_m2_equals_m1(endogeneity_fit: DriversFit) -> None:
    m1, m2 = estimates(endogeneity_fit, "M1"), estimates(endogeneity_fit, "M2")
    for term, e in m1.items():
        np.testing.assert_allclose(e.estimate, m2[term].estimate, rtol=1e-6, atol=1e-8)
