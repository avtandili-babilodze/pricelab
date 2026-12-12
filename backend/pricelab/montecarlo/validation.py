"""`run_validation`: truth vs. estimate on one dataset, then the Monte Carlo study (PLAN 7.6).

Like verifying a game's RTP by simulating millions of rounds: re-simulate many markets whose
true parameters are known, refit every model, and measure how far the estimates land from
the truth (bias, RMSE) and how often the 95% intervals contain it (coverage).

Markets run in parallel processes (joblib). Each market's seed is derived from
(config.seed, scenario, market index), and results are aggregated in that order, so the study
is reproducible whatever the number of processes or the order in which they finish. Progress is
reported after every market, which is also how a cancelled job stops.
"""

from __future__ import annotations

import os
import warnings
from datetime import UTC, datetime

import numpy as np
from joblib import Parallel, delayed

from pricelab.errors import NotSimulated
from pricelab.models.forward import fit_drivers
from pricelab.models.forward.terms import term_info, true_value
from pricelab.montecarlo.scenarios import SCENARIO_CODES, SCENARIOS, scenario_config
from pricelab.montecarlo.summary import (
    Verdict,
    checks,
    collect,
    monte_carlo_rows,
    summarise,
)
from pricelab.montecarlo.worker import MarketOutcome, MarketTask, run_market
from pricelab.progress import ProgressFn, noop_progress, sub_progress
from pricelab.schema import (
    ALL_MODELS,
    Dataset,
    DriversConfig,
    DriversResult,
    ModelEstimate,
    ModelId,
    Notice,
    TruthComparison,
    ValidationConfig,
    ValidationResult,
    ValidationScenario,
)
from pricelab.text import count, number, of_total, percent

SINGLE_RUN_SHARE = 0.15
"""Share of the progress bar for the single-dataset comparison."""


def run_validation(
    dataset: Dataset,
    config: ValidationConfig,
    *,
    drivers: DriversResult | None = None,
    progress: ProgressFn = noop_progress,
) -> ValidationResult:
    """Compare estimates with the truth on this dataset, then run the Monte Carlo study.

    `dataset` must be simulated (raise `pricelab.errors.NotSimulated` otherwise). The Monte Carlo
    markets reuse its simulation config, resized to `config.n_products` x `config.n_days`, with
    each scenario's overrides applied. `drivers`, when given, is reused for the single-run
    comparison instead of refitting.
    """
    return validate(dataset, config, drivers=drivers, progress=progress)


def validate(
    dataset: Dataset,
    config: ValidationConfig,
    *,
    drivers: DriversResult | None = None,
    progress: ProgressFn = noop_progress,
    n_jobs: int | None = None,
) -> ValidationResult:
    """`run_validation` with a cap on the worker processes (default: all cores but one)."""
    if dataset.truth is None or dataset.source != "simulated":
        raise NotSimulated(
            "Validation needs simulated data: only the simulator knows the true parameters."
        )
    models = [m for m in ALL_MODELS if m in config.models]
    if drivers is None:
        progress(0.0, "Fitting the models on this dataset")
        drivers = fit_drivers(
            dataset,
            DriversConfig(models=models),
            progress=sub_progress(progress, 0.0, SINGLE_RUN_SHARE),
        ).result
    single = single_run(dataset, drivers)

    tasks = _tasks(dataset, config, models)
    outcomes = _run_markets(tasks, sub_progress(progress, SINGLE_RUN_SHARE, 1.0), n_jobs)
    stats = collect(outcomes)
    verdicts = summarise(stats, outcomes, list(config.scenarios), models)
    progress(1.0, "Validation finished")
    return ValidationResult(
        dataset_id=dataset.id,
        created_at=datetime.now(UTC),
        config=config,
        single_run=single,
        scenarios=[SCENARIOS[s] for s in config.scenarios],
        monte_carlo=sorted(
            monte_carlo_rows(stats),
            key=lambda r: (config.scenarios.index(r.scenario), ALL_MODELS.index(r.model_id)),
        ),
        summary=[v.summary for v in verdicts],
        checks=checks(verdicts),
        explanation=explanation(verdicts, config),
        notices=_notices(dataset, outcomes, verdicts, models, config),
    )


# --------------------------------------------------------------------------- single dataset


def single_run(dataset: Dataset, drivers: DriversResult) -> list[TruthComparison]:
    """Every true parameter of this dataset next to each model's estimate of it."""
    truth = dataset.truth
    assert truth is not None
    terms = [f"elasticity:{c}" for c in truth.elasticity]
    terms += [f"cross:{c}" for c in truth.cross_elasticity]
    terms += [f"event:{e}" for e in truth.event_lifts]
    terms += (["rho"] if truth.cross_elasticity else []) + ["own_low_stock"]
    rows = []
    for term in terms:
        value = true_value(term, truth)
        if value is None:
            continue
        estimates = []
        for model in drivers.models:
            if model.status != "ok":
                continue
            by_term = {e.term: e for e in model.estimates}
            found = by_term.get(term)
            if found is None and term.startswith("elasticity:"):
                found = by_term.get("elasticity:all")
            if found is None:
                continue
            covered = (
                None
                if found.ci_low is None or found.ci_high is None
                else bool(found.ci_low <= value <= found.ci_high)
            )
            estimates.append(
                ModelEstimate(
                    model_id=model.model_id,
                    estimate=found.estimate,
                    ci_low=found.ci_low,
                    ci_high=found.ci_high,
                    covered=covered,
                )
            )
        if estimates:
            label, group, _ = term_info(term)
            rows.append(
                TruthComparison(
                    parameter=term, label=label, group=group, true_value=value, estimates=estimates
                )
            )
    return rows


# --------------------------------------------------------------------------- Monte Carlo


def market_seed(base_seed: int, scenario: ValidationScenario, index: int) -> int:
    """A reproducible, well-mixed seed per market (numpy's SeedSequence)."""
    sequence = np.random.SeedSequence([base_seed, SCENARIO_CODES[scenario], index])
    return int(sequence.generate_state(1)[0] % (2**31 - 1))


def _tasks(dataset: Dataset, config: ValidationConfig, models: list[ModelId]) -> list[MarketTask]:
    assert dataset.truth is not None
    base = dataset.truth.config
    return [
        MarketTask(
            scenario=scenario,
            index=i,
            config=scenario_config(
                base,
                scenario,
                n_products=config.n_products,
                n_days=config.n_days,
                seed=market_seed(config.seed, scenario, i),
            ),
            models=tuple(models),
        )
        for scenario in config.scenarios
        for i in range(config.n_markets)
    ]


def _run_markets(
    tasks: list[MarketTask], progress: ProgressFn, n_jobs: int | None
) -> list[MarketOutcome]:
    workers = n_jobs or max(1, (os.cpu_count() or 2) - 1)
    workers = min(workers, len(tasks))
    progress(
        0.0,
        f"Simulating and fitting {count(len(tasks), 'market')} on {count(workers, 'process')}",
    )
    if workers == 1:
        outcomes = []
        for done, task in enumerate(tasks, start=1):
            outcomes.append(run_market(task))
            progress(done / len(tasks), f"Monte Carlo: {of_total(done, len(tasks), 'market')}")
        return outcomes
    results = Parallel(n_jobs=workers, return_as="generator_unordered")(
        delayed(run_market)(task) for task in tasks
    )
    outcomes = []
    try:
        for done, outcome in enumerate(results, start=1):
            outcomes.append(outcome)
            progress(done / len(tasks), f"Monte Carlo: {of_total(done, len(tasks), 'market')}")
    finally:
        close = getattr(results, "close", None)
        if close is not None:  # on cancellation: stop the pending markets
            with warnings.catch_warnings():  # joblib warns that it cancelled them: intended
                warnings.simplefilter("ignore", UserWarning)
                close()
    return sorted(outcomes, key=lambda o: (SCENARIO_CODES[o.scenario], o.index))


# --------------------------------------------------------------------------- words


def _summary_of(verdicts: list[Verdict], scenario: str, model_id: str) -> Verdict | None:
    for v in verdicts:
        if v.summary.scenario == scenario and v.summary.model_id == model_id:
            return v
    return None


def _describe(v: Verdict | None) -> str:
    if v is None:
        return "not run"
    s = v.summary
    text = f"off by {percent(s.mean_abs_relative_bias)} on average"
    if s.mean_coverage_95 is not None:
        text += (
            f", and its 95% intervals contained the truth {percent(s.mean_coverage_95)} of the time"
        )
    return text


def explanation(verdicts: list[Verdict], config: ValidationConfig) -> list[str]:
    """Plain-English paragraphs with the study's own numbers."""
    paragraphs = [
        f"These are simulated markets: {number(config.n_markets)} per scenario, "
        f"{count(config.n_products, 'product')} over {count(config.n_days, 'day')} each, with "
        "known true elasticities. A good method "
        "lands on the truth on average (small bias) and its 95% intervals contain the truth in "
        "about 95% of the markets (coverage). Simulation proves the method, not facts about any "
        "real market."
    ]
    first = config.scenarios[0]
    m0 = _summary_of(verdicts, first, "M0")
    if m0 is not None:
        paragraphs.append(
            "The naive model (M0) regresses sales on price and nothing else. Discounts happen "
            "before New Year and Black Friday, when demand is high anyway, so it gives the "
            "discount the credit for the holiday; and without product effects it compares cheap "
            f"products that sell a lot with expensive ones that sell little. It was "
            f"{_describe(m0)} in the {first} scenario."
        )
    if "censoring" in config.scenarios:
        m1 = _summary_of(verdicts, "censoring", "M1")
        m2 = _summary_of(verdicts, "censoring", "M2")
        paragraphs.append(
            "Stockouts hide demand. The controlled model (M1) has the right controls but reads "
            "sales as demand: on a sold-out day sales stop at the stock level, and sell-outs "
            "cluster on promotion and holiday days, so the days with the lowest prices and the "
            f"biggest events look weaker than they were. M1 was {_describe(m1)}. M2 treats a "
            "sold-out day as 'demand was at least this much', using P(demand >= sales) in the "
            f"likelihood, and was {_describe(m2)}."
        )
    if "endogeneity" in config.scenarios:
        m2 = _summary_of(verdicts, "endogeneity", "M2")
        m4 = _summary_of(verdicts, "endogeneity", "M4")
        paragraphs.append(
            "When the shop raises prices because demand is strong (and cuts them when sales are "
            "slow), high prices go together with strong demand, and any regression of sales on "
            "price mistakes part of that for a weak price effect. More controls cannot fix it, "
            f"because the demand shock is unobserved: M2 was {_describe(m2)}. Supplier-cost "
            "shocks move the price but not demand, so M4 uses them as an instrument (a control "
            f"function) and was {_describe(m4)}."
        )
    if "combined" in config.scenarios:
        m4 = _summary_of(verdicts, "combined", "M4")
        paragraphs.append(
            "With both problems at once, only a model that fixes both, the censored likelihood "
            f"plus the cost instrument (M4), can recover the truth: it was {_describe(m4)}."
        )
    m3 = _summary_of(verdicts, first, "M3")
    if m3 is not None:
        paragraphs.append(
            "M3 pulls each category's elasticity a little toward the average of all categories "
            "(empirical Bayes). That trades a small bias for extreme categories for less noise; "
            f"here it was {_describe(m3)} in the {first} scenario."
        )
    return paragraphs


def _notices(
    dataset: Dataset,
    outcomes: list[MarketOutcome],
    verdicts: list[Verdict],
    models: list[ModelId],
    config: ValidationConfig,
) -> list[Notice]:
    notices = [
        Notice(
            level="info",
            code="simulated_data",
            message="Validation uses simulated markets, where the true parameters are known.",
        )
    ]
    broken = [o for o in outcomes if o.error]
    if broken:
        notices.append(
            Notice(
                level="warning",
                code="markets_failed",
                message=f"{count(len(broken), 'simulated market')} could not be fitted at all; "
                + (
                    "it is counted as a failure"
                    if len(broken) == 1
                    else "they are counted as failures"
                )
                + f" (first error: {broken[0].error}).",
            )
        )
    judged = {(v.summary.scenario, v.summary.model_id) for v in verdicts}
    for scenario in config.scenarios:
        for model_id in models:
            if (scenario, model_id) in judged:
                continue
            skipped = sum(model_id in o.skipped for o in outcomes if o.scenario == scenario)
            reason = "it was skipped in every market" if skipped else "it never fitted successfully"
            notices.append(
                Notice(
                    level="warning",
                    code="model_not_validated",
                    message=f"{model_id} has no Monte Carlo result for the {scenario} scenario: "
                    f"{reason}"
                    + (
                        " (the simulation has no supplier-cost shocks, so there is no instrument)."
                        if model_id == "M4"
                        and dataset.truth
                        and dataset.truth.config.cost_shock_sd == 0
                        else "."
                    ),
                )
            )
    if config.n_markets < 20:
        notices.append(
            Notice(
                level="info",
                code="small_study",
                message=f"Only {count(config.n_markets, 'market')} per scenario: bias and "
                "coverage are rough; the pass bands are widened for Monte Carlo noise.",
            )
        )
    return notices
