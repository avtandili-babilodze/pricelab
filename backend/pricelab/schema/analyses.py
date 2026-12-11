"""Results of the analyses that run as background jobs.

- Drivers: the forward-model ladder M0-M4 (PLAN 7.1).
- Validation: truth vs. estimate and the Monte Carlo study (PLAN 7.6), simulated data only.
- Accuracy: the time-split backtest (PLAN 7.3).
- Competitor forecast: the reverse model (PLAN 7.2).
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import Field

from pricelab.schema.common import ApiModel, Estimate, ModelId, Notice, TermGroup

# --------------------------------------------------------------------------- drivers (M0-M4)

ALL_MODELS: tuple[ModelId, ...] = ("M0", "M1", "M2", "M3", "M4")


class DriversConfig(ApiModel):
    models: list[ModelId] = Field(
        default_factory=lambda: list(ALL_MODELS),
        min_length=1,
        description="Which models to fit. Models that need missing inputs are skipped.",
    )


class ModelFit(ApiModel):
    model_id: ModelId
    name: str = Field(description="Short name, e.g. 'Stockout-corrected GLM'.")
    method: str = Field(description="One sentence on how it is estimated.")
    status: Literal["ok", "skipped", "failed"]
    status_reason: str | None = Field(None, description="Why it was skipped or failed.")
    n_obs: int | None = None
    n_params: int | None = None
    log_likelihood: float | None = None
    aic: float | None = None
    fit_seconds: float | None = None
    estimates: list[Estimate] = Field(default_factory=list)


class DriversResult(ApiModel):
    dataset_id: str
    created_at: datetime
    is_simulated: bool
    primary_model_id: ModelId = Field(
        description="The most complete model that fitted; What-if and Best price use it."
    )
    models: list[ModelFit]
    notices: list[Notice] = Field(default_factory=list)


# --------------------------------------------------------------------------- validation

ValidationScenario = Literal["censoring", "endogeneity", "combined"]
"""Monte Carlo scenarios, each built to fool a specific naive method:

- censoring: frequent stockouts, price does not react to demand shocks (M2 should be unbiased);
- endogeneity: no stockouts, price reacts to demand shocks (only M4 should be unbiased);
- combined: both problems at once (M4, which also corrects for stockouts, should be unbiased).
"""


class ValidationConfig(ApiModel):
    n_markets: int = Field(100, ge=5, le=1000, description="Simulated markets per scenario.")
    n_products: int = Field(60, ge=12, le=400, description="Products per simulated market.")
    n_days: int = Field(365, ge=120, le=1460, description="Days per simulated market.")
    seed: int = Field(1, ge=0, le=2**31 - 1)
    scenarios: list[ValidationScenario] = Field(
        default_factory=lambda: ["censoring", "endogeneity"], min_length=1
    )
    models: list[ModelId] = Field(default_factory=lambda: list(ALL_MODELS), min_length=1)


class ScenarioInfo(ApiModel):
    key: ValidationScenario
    label: str
    description: str
    settings: dict[str, float | str] = Field(
        description="Simulator settings this scenario overrides, e.g. {'stockout_level': 'high'}."
    )


class ModelEstimate(ApiModel):
    model_id: ModelId
    estimate: float
    ci_low: float | None
    ci_high: float | None
    covered: bool | None = Field(description="Whether the 95% interval contains the truth.")


class TruthComparison(ApiModel):
    """One true parameter of *this* dataset next to every model's estimate of it."""

    parameter: str = Field(description="Term key, as in Estimate.term.")
    label: str
    group: TermGroup
    true_value: float
    estimates: list[ModelEstimate]


class MonteCarloRow(ApiModel):
    """How one estimator did for one parameter over many re-simulated markets."""

    scenario: ValidationScenario
    model_id: ModelId
    parameter: str
    label: str
    group: TermGroup
    true_value: float
    mean_estimate: float
    bias: float = Field(description="Mean of (estimate - truth).")
    relative_bias: float | None = Field(description="bias / |truth| (null when truth is 0).")
    rmse: float
    coverage_95: float | None = Field(description="Share of runs whose 95% CI contains the truth.")
    n_runs: int = Field(description="Runs in which this model fitted successfully.")


class MonteCarloSummary(ApiModel):
    """Headline per scenario and model, averaged over the elasticity parameters."""

    scenario: ValidationScenario
    model_id: ModelId
    mean_abs_relative_bias: float
    mean_coverage_95: float | None
    n_runs: int
    n_failed: int
    expected_unbiased: bool = Field(
        description="Whether theory says this model should be unbiased in this scenario."
    )
    passed: bool | None = Field(
        description="For models expected to be unbiased: coverage in [0.90, 0.98] and small "
        "bias. For the others: visibly biased. Null if it could not be judged."
    )


class ValidationCheck(ApiModel):
    name: str
    passed: bool
    detail: str


class ValidationResult(ApiModel):
    dataset_id: str
    created_at: datetime
    config: ValidationConfig
    single_run: list[TruthComparison] = Field(description="This dataset: truth vs. each model.")
    scenarios: list[ScenarioInfo]
    monte_carlo: list[MonteCarloRow]
    summary: list[MonteCarloSummary]
    checks: list[ValidationCheck]
    explanation: list[str] = Field(
        description="Plain-English paragraphs: why the naive models fail and the others do not."
    )
    notices: list[Notice] = Field(default_factory=list)


# --------------------------------------------------------------------------- accuracy

ForecastModelId = Literal["seasonal_naive", "glm", "lightgbm"]


class AccuracyConfig(ApiModel):
    holdout_weeks: int = Field(8, ge=2, le=26, description="Length of the test window.")
    rolling_origins: int = Field(
        1, ge=1, le=4, description="Number of successive test windows (rolling-origin backtest)."
    )
    glm_model: Literal["M1", "M2"] = "M2"


class ForecastMetrics(ApiModel):
    model_id: ForecastModelId
    label: str
    wape: float = Field(description="Σ|actual - predicted| / Σ actual.")
    rmse: float
    mae: float
    bias: float = Field(description="Σ(predicted - actual) / Σ actual (positive = over-forecast).")
    coverage_80: float | None = Field(description="Share of actuals inside the 80% interval.")
    coverage_95: float | None = Field(description="Share of actuals inside the 95% interval.")
    n_test: int


class PredVsActualPoint(ApiModel):
    """Totals over all products for one test date."""

    date: date
    actual: float
    seasonal_naive: float
    glm: float
    lightgbm: float


class FeatureImportance(ApiModel):
    feature: str
    importance: float = Field(ge=0, description="Share of total LightGBM gain (sums to 1).")


class AccuracyResult(ApiModel):
    dataset_id: str
    created_at: datetime
    config: AccuracyConfig
    train_start: date
    train_end: date
    test_start: date
    test_end: date
    metrics: list[ForecastMetrics]
    daily_totals: list[PredVsActualPoint]
    feature_importance: list[FeatureImportance]
    notes: list[str] = Field(
        default_factory=list, description="Plain-English reading of the comparison."
    )
    notices: list[Notice] = Field(default_factory=list)


# --------------------------------------------------------------------------- competitor forecast

ClassifierId = Literal["base_rate", "last_year", "logistic", "lightgbm"]


class CompetitorForecastConfig(ApiModel):
    horizon_weeks: int = Field(2, ge=1, le=8, description="Weeks ahead to forecast (2 = 14 days).")
    discount_threshold: float = Field(
        0.20,
        ge=0.01,
        le=0.5,
        description=(
            "A price counts as discounted at this depth or deeper. The default is 20% because "
            "small everyday markdowns make almost every week a 'discount week' at 5%."
        ),
    )
    holdout_weeks: int = Field(12, ge=4, le=52, description="Backtest window for the metrics.")


class DiscountForecastCell(ApiModel):
    """P(competitor discounts at least one product of the category by at least the threshold
    depth during the week)."""

    competitor: str
    category: str
    week_start: date
    probability: float = Field(ge=0, le=1)
    expected_depth: float | None = Field(
        None, description="Expected discount depth if they do discount (0..1)."
    )
    base_rate: float = Field(ge=0, le=1, description="Historical rate for this cell, to compare.")


class ClassifierMetrics(ApiModel):
    model_id: ClassifierId
    label: str
    auc: float | None = Field(description="Area under the ROC curve (0.5 = guessing).")
    brier: float = Field(description="Mean squared error of the probabilities (lower is better).")
    log_loss: float | None
    n_test: int
    positive_rate: float


class CalibrationBin(ApiModel):
    model_id: ClassifierId
    bin_lo: float
    bin_hi: float
    mean_predicted: float
    observed_rate: float
    n: int


class CompetitorForecastResult(ApiModel):
    dataset_id: str
    created_at: datetime
    config: CompetitorForecastConfig
    available: bool = Field(description="False when there is no competitor data.")
    unavailable_reason: str | None = None
    as_of: date | None = Field(None, description="Forecast origin: the last date in the data.")
    chosen_model: ClassifierId | None = None
    drivers: list[Estimate] = Field(
        default_factory=list, description="What drives competitor discount depth (regression)."
    )
    forecast: list[DiscountForecastCell] = Field(default_factory=list)
    metrics: list[ClassifierMetrics] = Field(default_factory=list)
    calibration: list[CalibrationBin] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    notices: list[Notice] = Field(default_factory=list)
