"""The competitor-discount forecast end to end on a market with known leaders and followers."""

from __future__ import annotations

import itertools
import re

import numpy as np
import pytest

from pricelab.errors import InvalidInput
from pricelab.models.reverse import run_competitor_forecast
from pricelab.models.reverse.forecast import prepare
from pricelab.models.reverse.panel import discount_week_rates
from pricelab.progress import JobCancelled
from pricelab.schema import CompetitorForecastConfig, CompetitorForecastResult, Dataset
from tests.reverse.reverse_data import CATEGORIES, PERSONALITIES, make_competitor_market

CONFIG = CompetitorForecastConfig(horizon_weeks=2, holdout_weeks=16)


@pytest.fixture(scope="module")
def result() -> CompetitorForecastResult:
    return run_competitor_forecast(make_competitor_market(seed=3, n_days=560), CONFIG)


def _metrics(result: CompetitorForecastResult) -> dict:
    return {m.model_id: m for m in result.metrics}


def test_without_competitor_data_the_forecast_is_unavailable() -> None:
    dataset = make_competitor_market(n_days=140)
    plain = Dataset(**{**dataset.__dict__, "competitor_prices": None})
    out = run_competitor_forecast(plain, CONFIG)
    assert out.available is False
    assert out.unavailable_reason
    assert "competitor" in out.unavailable_reason
    assert out.forecast == []
    assert out.metrics == []
    assert out.as_of is None
    assert [n.code for n in out.notices] == ["no_competitor_data"]


def test_metrics_table_for_all_four_models(result: CompetitorForecastResult) -> None:
    metrics = _metrics(result)
    assert list(metrics) == ["base_rate", "last_year", "logistic", "lightgbm"]
    n_test = len(PERSONALITIES) * len(CATEGORIES) * CONFIG.holdout_weeks * CONFIG.horizon_weeks
    assert {m.n_test for m in result.metrics} == {n_test}
    assert len({m.positive_rate for m in result.metrics}) == 1
    assert result.chosen_model == min(result.metrics, key=lambda m: m.brier).model_id


def test_models_learn_the_leader_follower_signal(result: CompetitorForecastResult) -> None:
    metrics = _metrics(result)
    for model_id in ("logistic", "lightgbm"):
        model = metrics[model_id]
        assert model.auc is not None
        assert model.auc > 0.8, f"{model_id} AUC {model.auc}"
        assert model.brier < 0.8 * metrics["base_rate"].brier
        assert model.brier < metrics["last_year"].brier
        assert model.log_loss is not None
        assert model.log_loss < metrics["base_rate"].log_loss


def test_calibration_bins_cover_the_test_rows(result: CompetitorForecastResult) -> None:
    n_test = result.metrics[0].n_test
    for model_id in ("logistic", "lightgbm"):
        bins = [b for b in result.calibration if b.model_id == model_id]
        assert sum(b.n for b in bins) == n_test
        assert all(b.bin_lo <= b.mean_predicted <= b.bin_hi for b in bins)


def test_forecast_cells(result: CompetitorForecastResult) -> None:
    assert result.available
    assert result.as_of is not None
    assert len(result.forecast) == len(PERSONALITIES) * len(CATEGORIES) * CONFIG.horizon_weeks
    starts = sorted({c.week_start for c in result.forecast})
    assert (starts[0] - result.as_of).days == 1
    assert [(b - a).days for a, b in itertools.pairwise(starts)] == [7]
    for cell in result.forecast:
        assert 0 <= cell.probability <= 1
        assert 0 <= cell.base_rate <= 1
        assert cell.expected_depth is None or CONFIG.discount_threshold <= cell.expected_depth < 1
    assert result.drivers
    assert all(d.group == "competitor_behaviour" for d in result.drivers)
    assert any("Rival A" in note for note in result.notes)
    result.model_validate(result.model_dump())


def test_works_without_competitor_list_prices() -> None:
    out = run_competitor_forecast(make_competitor_market(n_days=420, with_list_price=False), CONFIG)
    assert "no_competitor_list_price" in {n.code for n in out.notices}
    assert _metrics(out)["lightgbm"].auc is not None


@pytest.mark.parametrize("n_days", [3, 150])
def test_too_short_history_is_rejected(n_days: int) -> None:
    with pytest.raises(InvalidInput, match="complete weeks of competitor prices for a 16-week"):
        run_competitor_forecast(make_competitor_market(n_days=n_days), CONFIG)


def test_notes_read_well(result: CompetitorForecastResult) -> None:
    notes = " ".join(result.notes)
    assert "forecast each of the last 16 weeks 1 to 2 weeks ahead" in notes
    assert "week(s)" not in notes
    backtest = next(n for n in result.notes if n.startswith("Backtest:"))
    assert re.search(r"fitted on the weeks before \d{1,2} [A-Z][a-z]{2} \d{4} and", backtest)
    depth = next(n for n in result.notes if n.startswith("How deep a discount"))
    assert re.search(r"off by \d+\.\d percentage points? on average, against", depth)
    regression = next(n for n in result.notes if n.startswith("The depth regression used"))
    assert "product-weeks, with standard errors clustered" in regression
    assert " pairs) and by week (" in regression


def test_forecast_is_deterministic_and_reports_progress() -> None:
    dataset = make_competitor_market(n_days=420)
    seen: list[float] = []
    first = run_competitor_forecast(dataset, CONFIG, progress=lambda f, m: seen.append(f))
    second = run_competitor_forecast(dataset, CONFIG)
    assert first.model_dump(exclude={"created_at"}) == second.model_dump(exclude={"created_at"})
    assert seen[0] == 0.0
    assert seen[-1] == 1.0
    assert all(b >= a for a, b in itertools.pairwise(seen))

    def cancel(fraction: float, message: str) -> None:
        if fraction > 0.3:
            raise JobCancelled

    with pytest.raises(JobCancelled):
        run_competitor_forecast(dataset, CONFIG, progress=cancel)


@pytest.mark.slow
def test_signal_is_learned_across_markets() -> None:
    """Over 8 independent markets, both learned models beat the base rate every time."""
    aucs, ratios = [], []
    for seed in range(8):
        out = run_competitor_forecast(make_competitor_market(seed=50 + seed), CONFIG)
        metrics = _metrics(out)
        for model_id in ("logistic", "lightgbm"):
            aucs.append(metrics[model_id].auc)
            ratios.append(metrics[model_id].brier / metrics["base_rate"].brier)
    assert min(aucs) > 0.75
    assert max(ratios) < 0.9
    assert np.mean(aucs) > 0.85


def test_extreme_threshold_warns_and_suggests_a_better_one() -> None:
    dataset = make_competitor_market(n_days=420)
    out = run_competitor_forecast(dataset, CONFIG.model_copy(update={"discount_threshold": 0.45}))
    warning = next(n for n in out.notices if n.code == "extreme_discount_rate")
    assert "45% threshold" in warning.message
    assert "Over the whole history, a 5% threshold" in warning.message


def test_threshold_rates_agree_with_the_weekly_cells() -> None:
    dataset = make_competitor_market(n_days=420)
    prepared = prepare(dataset, CONFIG)
    rates = discount_week_rates(prepared.daily, prepared.grid, (0.05, CONFIG.discount_threshold))
    assert rates[CONFIG.discount_threshold] == pytest.approx(prepared.cells["y"].mean())
    assert CONFIG.discount_threshold > 0.05
    assert rates[CONFIG.discount_threshold] < rates[0.05]
