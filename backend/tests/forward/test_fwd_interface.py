"""The fitted models as other packages use them: the DemandModel protocol and the result."""

from __future__ import annotations

import json
import re

import joblib
import numpy as np
import pandas as pd
import pytest

from pricelab.errors import InvalidInput
from pricelab.models.demand import DemandModel, scenario_from_history
from pricelab.models.forward import DriversFit, GlmDemandModel
from pricelab.models.forward.shrinkage import shrink
from pricelab.schema import Dataset, DriversResult

TERM_PATTERN = re.compile(
    r"^(elasticity:.+|cross:.+|event:[a-z_]+|rho|own_low_stock|control_function|log_theta)$"
)


@pytest.fixture(scope="module")
def scenario(default_market: Dataset) -> pd.DataFrame:
    history = scenario_from_history(default_market)
    return history[history["product_id"].isin(["P0001", "P0030"])].reset_index(drop=True)


def test_every_model_satisfies_the_protocol(default_fit: DriversFit) -> None:
    assert set(default_fit.models) == {"M0", "M1", "M2", "M3", "M4"}
    for model_id, model in default_fit.models.items():
        assert isinstance(model, DemandModel), model_id
        assert model.model_id == model_id
        assert model.params.shape == (len(model.param_names),)
        assert model.cov.shape == (len(model.params), len(model.params))
        assert np.all(np.isfinite(model.cov))


def test_models_survive_pickling(default_fit: DriversFit, scenario: pd.DataFrame, tmp_path) -> None:
    for model_id, model in default_fit.models.items():
        path = tmp_path / f"{model_id}.joblib"
        joblib.dump(model, path)
        loaded = joblib.load(path)
        np.testing.assert_array_equal(loaded.predict_mean(scenario), model.predict_mean(scenario))


def test_prediction_shapes(default_fit: DriversFit, scenario: pd.DataFrame) -> None:
    rng = np.random.default_rng(0)
    for model in default_fit.models.values():
        mean = model.predict_mean(scenario)
        assert mean.shape == (len(scenario),)
        assert np.all(np.isfinite(mean))
        assert np.all(mean >= 0)
        draws = model.draw_params(7, rng)
        assert draws.shape == (7, len(model.params))
        assert model.predict_mean(scenario, draws).shape == (7, len(scenario))
        assert model.elasticity("P0001", draws).shape == (7,)
        assert np.ndim(model.elasticity("P0001")) == 0


@pytest.mark.parametrize("model_id", ["M1", "M2", "M3", "M4"])
def test_price_response_is_the_category_elasticity(
    default_fit: DriversFit, scenario: pd.DataFrame, model_id: str
) -> None:
    """For a constant-elasticity model, demand(0.9 p) / demand(p) = 0.9^ε exactly."""
    model = default_fit.models[model_id]
    ratio = model.predict_mean(scenario.assign(price=scenario["price"] * 0.9)) / model.predict_mean(
        scenario
    )
    expected = np.array([0.9 ** model.elasticity(p) for p in scenario["product_id"]])
    np.testing.assert_allclose(ratio, expected, rtol=1e-10)


def test_event_override_multiplies_demand_by_the_lift(
    default_fit: DriversFit, scenario: pd.DataFrame
) -> None:
    model = default_fit.models["M2"]
    plain = scenario[scenario["date"] == pd.Timestamp("2024-03-20")]
    lift = model.params[model.param_names.index("event:black_friday")]
    boosted = model.predict_mean(plain.assign(events=[("black_friday",)] * len(plain)))
    np.testing.assert_allclose(boosted / model.predict_mean(plain), np.exp(lift), rtol=1e-10)


def test_predicts_dates_after_the_data(default_fit: DriversFit, scenario: pd.DataFrame) -> None:
    future = scenario.head(30).assign(
        date=pd.date_range("2025-06-01", periods=30), events=[()] * 30
    )
    for model in default_fit.models.values():
        mean = model.predict_mean(future)
        assert np.all(np.isfinite(mean))
        assert np.all(mean > 0)


def test_unknown_product_is_an_invalid_input(
    default_fit: DriversFit, scenario: pd.DataFrame
) -> None:
    with pytest.raises(InvalidInput):
        default_fit.models["M2"].predict_mean(scenario.head(2).assign(product_id="P9999"))
    with pytest.raises(InvalidInput):
        default_fit.models["M2"].elasticity("P9999")


def test_parameter_draws_follow_the_covariance(default_fit: DriversFit) -> None:
    model = default_fit.models["M2"]
    draws = model.draw_params(20000, np.random.default_rng(1))
    se = np.sqrt(np.diag(model.cov))
    np.testing.assert_allclose(
        draws.mean(axis=0), model.params, atol=float(4 * se.max() / np.sqrt(20000))
    )
    np.testing.assert_allclose(draws.std(axis=0), se, rtol=0.05)


def test_m4_predicts_the_average_structural_function(
    default_fit: DriversFit, scenario: pd.DataFrame
) -> None:
    """exp(α + x'β) times the average of exp(λ v) over the first-stage residuals."""
    model = default_fit.models["M4"]
    assert isinstance(model, GlmDemandModel)
    assert model.cf_residuals is not None
    lam = model.params[model.param_names.index("control_function")]
    without = GlmDemandModel(
        model_id="M4",
        spec=model.spec,
        beta_names=model.beta_names,
        params=model.params.copy(),
        cov=model.cov,
        dispersion=model.dispersion,
    )
    factor = np.mean(np.exp(lam * model.cf_residuals))
    np.testing.assert_allclose(
        model.predict_mean(scenario), factor * without.predict_mean(scenario)
    )


def test_m3_is_m2_with_shrunk_elasticities(default_fit: DriversFit) -> None:
    m2, m3 = default_fit.models["M2"], default_fit.models["M3"]
    index = np.array([i for i, n in enumerate(m2.param_names) if n.startswith("elasticity:")])
    expected = shrink(m2.params[index], np.diag(m2.cov)[index])
    np.testing.assert_allclose(m3.params[index], expected.estimate)
    np.testing.assert_allclose(np.diag(m3.cov)[index], expected.variance)
    others = np.setdiff1d(np.arange(len(m2.params)), index)
    np.testing.assert_array_equal(m3.params[others], m2.params[others])
    # Every category moves toward the common mean, never past it.
    toward = (m3.params[index] - m2.params[index]) * (expected.mean - m2.params[index])
    assert np.all(toward >= 0)
    assert np.all(
        np.abs(m3.params[index] - expected.mean) <= np.abs(m2.params[index] - expected.mean)
    )


def test_result_is_valid_json_with_truth(default_fit: DriversFit) -> None:
    result = default_fit.result
    again = DriversResult.model_validate(json.loads(result.model_dump_json()))
    assert again == result
    assert result.primary_model_id == "M4"
    assert result.is_simulated
    assert {m.model_id: m.status for m in result.models} == dict.fromkeys(
        ["M0", "M1", "M2", "M3", "M4"], "ok"
    )
    for model in result.models:
        for e in model.estimates:
            assert TERM_PATTERN.match(e.term), e.term
            if (
                e.term.startswith(("elasticity:", "cross:", "event:"))
                and e.term != "elasticity:all"
            ):
                assert e.true_value is not None
            if e.term.startswith("event:") or e.term in ("rho", "own_low_stock"):
                assert e.effect_pct == pytest.approx(100 * np.expm1(e.estimate))
                assert e.effect_pct_ci_low <= e.effect_pct <= e.effect_pct_ci_high
            else:
                assert e.effect_pct is None
    codes = {n.code for n in result.notices}
    assert {"simulated_data", "first_stage_f", "shrinkage"} <= codes
