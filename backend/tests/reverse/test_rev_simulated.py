"""The competitor forecast on the real simulator, whose competitors have known personalities.

The simulator's default competitors are two *leaders* (Rival A and Rival D: they discount a
category from a few days before each big retail event until it ends) and two *followers*
(Rival B and Rival C: they copy the leaders' discounts after 2-5 days); every shop also runs
small random promotions, and nobody reacts to our prices or to their own stock. So the truth
behind the drivers table is known: followers react to rivals' discounts, leaders do not; our
discounts and their stock have no effect.

Market size and threshold. The tests use 60 products over the default 730 days, so that the
backtest window (the last 12 weeks before the data end in late December) contains Black Friday
and the pre-New-Year season, when the leaders act. At the schema's default threshold of 5% the
default 200-product market is degenerate: each category has about 33 products, and the random
5-20% promotions make "at least one product discounted by 5% in the week" true in practically
every competitor-category week. The tests therefore use a 20% threshold, which only campaigns
reach, and the last test documents the degenerate default.
"""

from __future__ import annotations

import time
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from pricelab.models.reverse import run_competitor_forecast
from pricelab.models.reverse.features import FEATURES
from pricelab.models.reverse.forecast import prepare
from pricelab.schema import (
    ClassifierMetrics,
    CompetitorForecastConfig,
    CompetitorForecastResult,
    Dataset,
    Estimate,
    SimulationConfig,
)
from pricelab.sim import simulate_market
from tests.reverse.reverse_data import scramble_after

CAMPAIGN_THRESHOLD = 0.20
OLD_DEFAULT_THRESHOLD = 0.05
"""The first default, degenerate on the default market (kept as a regression check)."""
CONFIG = CompetitorForecastConfig(discount_threshold=CAMPAIGN_THRESHOLD)
LEADERS = ("Rival A", "Rival D")
FOLLOWERS = ("Rival B", "Rival C")
BASELINES = ("base_rate", "last_year")
LEARNED = ("logistic", "lightgbm")


def simulate(seed: int, n_products: int = 60) -> Dataset:
    config = SimulationConfig(n_products=n_products, seed=seed)
    return simulate_market(config, dataset_id=f"rev-sim-{seed}")


def _metrics(result: CompetitorForecastResult) -> dict[str, ClassifierMetrics]:
    return {m.model_id: m for m in result.metrics}


def _drivers(result: CompetitorForecastResult) -> dict[str, Estimate]:
    return {e.term: e for e in result.drivers}


def beats_baselines(result: CompetitorForecastResult, model_id: str) -> bool:
    """Higher AUC and lower Brier score than both the base rate and the same week last year."""
    metrics = _metrics(result)
    model = metrics[model_id]
    return all(
        model.auc is not None
        and metrics[b].auc is not None
        and model.auc > metrics[b].auc  # type: ignore[operator]
        and model.brier < metrics[b].brier
        for b in BASELINES
    )


def personalities_recovered(drivers: dict[str, Estimate]) -> bool:
    """Every follower reacts significantly to rivals' discounts last week, more than any leader,
    and leaders discount more ahead of events than followers do (on average)."""
    rivals = {k: drivers[f"rivals_discount_lag:{k}"] for k in (*LEADERS, *FOLLOWERS)}
    followers_react = all(rivals[k].ci_low is not None and rivals[k].ci_low > 0 for k in FOLLOWERS)
    ordered = min(rivals[k].estimate for k in FOLLOWERS) > max(rivals[k].estimate for k in LEADERS)
    pre_event = {k: drivers[f"pre_event:{k}"].estimate for k in (*LEADERS, *FOLLOWERS)}
    leaders_first = np.mean([pre_event[k] for k in LEADERS]) > np.mean(
        [pre_event[k] for k in FOLLOWERS]
    )
    return followers_react and ordered and bool(leaders_first)


def rejects_zero(estimate: Estimate) -> bool:
    """The 95% interval excludes 0."""
    assert estimate.ci_low is not None
    assert estimate.ci_high is not None
    return estimate.ci_low > 0 or estimate.ci_high < 0


@pytest.fixture(scope="module")
def market() -> Dataset:
    return simulate(seed=0)


@pytest.fixture(scope="module")
def result(market: Dataset) -> CompetitorForecastResult:
    return run_competitor_forecast(market, CONFIG)


def test_the_holdout_has_campaigns_to_forecast(result: CompetitorForecastResult) -> None:
    metrics = _metrics(result)
    assert list(metrics) == ["base_rate", "last_year", "logistic", "lightgbm"]
    # 4 competitors x 6 categories x 12 weeks x 2 horizons.
    assert {m.n_test for m in result.metrics} == {4 * 6 * 12 * 2}
    assert 0.2 < metrics["base_rate"].positive_rate < 0.8
    assert not [n for n in result.notices if n.level == "warning"]
    result.model_validate(result.model_dump())


def test_learned_models_beat_both_baselines_on_auc_and_brier(
    result: CompetitorForecastResult,
) -> None:
    for model_id in LEARNED:
        assert beats_baselines(result, model_id), _metrics(result)[model_id]
        assert _metrics(result)[model_id].auc > 0.9  # type: ignore[operator]
    assert result.chosen_model in LEARNED


def test_drivers_recover_leaders_and_followers(result: CompetitorForecastResult) -> None:
    drivers = _drivers(result)
    assert personalities_recovered(drivers)
    # Personalities are reported next to the estimates on simulated data.
    assert any("Rival A = leader" in note for note in result.notes)
    followers_note = next(n for n in result.notes if n.startswith("Follow rivals"))
    assert all(k in followers_note for k in FOLLOWERS)


def test_forecast_cells_cover_every_competitor_and_category(
    result: CompetitorForecastResult,
) -> None:
    cells = result.forecast
    assert len(cells) == 4 * 6 * CONFIG.horizon_weeks
    assert {c.competitor for c in cells} == {*LEADERS, *FOLLOWERS}
    assert result.as_of is not None
    assert min(c.week_start for c in cells) == result.as_of + timedelta(days=1)
    for cell in cells:
        assert 0.0 <= cell.probability <= 1.0
        assert cell.expected_depth is None or CAMPAIGN_THRESHOLD <= cell.expected_depth < 1.0


def test_no_leakage_on_simulated_data(market: Dataset) -> None:
    """The leakage check of test_rev_leakage, on the simulator's tables."""
    original = prepare(market, CONFIG)
    cut_week = -12
    cut = original.grid.start_of(np.array([cut_week + 1]))[0] - pd.Timedelta(days=1)
    tampered = prepare(scramble_after(market, cut, seed=5), CONFIG)
    keys = ["competitor", "category", "origin", "horizon"]
    before = original.rows.set_index(keys).sort_index()
    after = tampered.rows.set_index(keys).sort_index()
    known = before.index.get_level_values("origin") <= cut_week
    features = [f for f in FEATURES if f not in keys]
    pd.testing.assert_frame_equal(before.loc[known, features], after.loc[known, features])
    assert not before.loc[~known, features].equals(after.loc[~known, features])


@pytest.mark.slow
def test_over_ten_simulated_markets() -> None:
    """Ten independent 60-product markets at the 20% threshold.

    Truth for the drivers: followers react to rivals, leaders do not, nobody reacts to our
    discount or to their own stock. A true null is rejected at 5% by chance, so a few
    rejections are expected: three or more of ten has probability 1.2%, five or more of twenty
    (the leaders' rivals slopes) 1.6%. Before the event_last_week and own_discount_lag
    controls, the same ten markets rejected "no reaction to our discount" five times (mean
    estimate −0.023) and called a leader a follower in 17 of 20 cases; with them: once
    (−0.009) and twice. The mean must stay economically negligible: a 20% discount of ours
    moving their depth by less than 0.3 percentage points.
    """
    rows = []
    for seed in range(10):
        out = run_competitor_forecast(simulate(seed), CONFIG)
        metrics, drivers = _metrics(out), _drivers(out)
        rows.append(
            {
                "positive_rate": metrics["base_rate"].positive_rate,
                **{f"auc_{m}": metrics[m].auc for m in metrics},
                **{f"brier_{m}": metrics[m].brier for m in metrics},
                "chosen": out.chosen_model,
                "logistic_wins": beats_baselines(out, "logistic"),
                "lightgbm_wins": beats_baselines(out, "lightgbm"),
                "chosen_wins": beats_baselines(out, str(out.chosen_model)),
                "personalities": personalities_recovered(drivers),
                "our_rejected": rejects_zero(drivers["our_discount_lag"]),
                "stock_rejected": rejects_zero(drivers["stock_signal"]),
                "our_estimate": drivers["our_discount_lag"].estimate,
                "leaders_rejected": sum(
                    rejects_zero(drivers[f"rivals_discount_lag:{k}"]) for k in LEADERS
                ),
            }
        )
    table = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("\n" + table.round(4).to_string())
    assert table["chosen_wins"].all()
    assert table["lightgbm_wins"].all()
    assert table["logistic_wins"].all()
    assert table["personalities"].all()
    assert table["our_rejected"].sum() <= 2
    assert table["stock_rejected"].sum() <= 2
    assert table["leaders_rejected"].sum() <= 4
    assert abs(table["our_estimate"].mean()) < 0.015


@pytest.mark.slow
def test_default_market_report() -> None:
    """The default simulated market (200 products, 730 days): the numbers quoted in
    docs/learning/05-reverse-and-accuracy.md, at the old 5% threshold and at the schema's
    default of 20%. Run with -m slow -s to see them."""
    assert CompetitorForecastConfig().discount_threshold == CAMPAIGN_THRESHOLD
    dataset = simulate_market(SimulationConfig(), dataset_id="default")
    lines = []
    for threshold in (OLD_DEFAULT_THRESHOLD, CAMPAIGN_THRESHOLD):
        config = CompetitorForecastConfig(discount_threshold=threshold)
        start = time.perf_counter()
        out = run_competitor_forecast(dataset, config)
        seconds = time.perf_counter() - start
        lines.append(f"threshold {threshold:.2f}: {seconds:.1f} s, chosen {out.chosen_model}")
        for m in out.metrics:
            auc = f"{m.auc:.3f}" if m.auc is not None else "None"
            log_loss = f"{m.log_loss:.3f}" if m.log_loss is not None else "inf"
            lines.append(
                f"  {m.label:<22} AUC {auc:>5}  Brier {m.brier:.4f}  log loss {log_loss:>5}  "
                f"positive rate {100 * m.positive_rate:.1f}%  n {m.n_test}"
            )
        lines.append("  notices: " + ", ".join(n.code for n in out.notices))
        lines += [
            f"    {e.term:<30} {e.estimate:+.4f}  [{e.ci_low:+.4f}, {e.ci_high:+.4f}]"
            for e in out.drivers
        ]
        if threshold == CAMPAIGN_THRESHOLD:
            assert beats_baselines(out, "logistic")
            assert beats_baselines(out, "lightgbm")
            assert personalities_recovered(_drivers(out))
        else:
            # The old 5% default was degenerate: every week is a discount week; a warning says
            # so and suggests a better threshold. This is why the default is now 20%.
            assert _metrics(out)["base_rate"].positive_rate > 0.95
            warning = next(n for n in out.notices if n.code == "extreme_discount_rate")
            assert "threshold would make" in warning.message
    print("\n" + "\n".join(lines))
