"""The application layer: what each API route actually does.

`AppServices` ties together the on-disk store, the background job runner and the service packages
(simulator, models, importer, optimiser, export, explain). Routers stay thin: they validate the
HTTP request, call one method here and return its result. Keeping the orchestration here (and
not in the routers) makes it testable without HTTP.

Analyses follow one pattern: `start_analysis` submits a job that loads the dataset, runs the
package's function and saves the result; `get_result` reads the latest saved result.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import TypeVar, cast

from pydantic import BaseModel

from pricelab import export, ingest, montecarlo, optimize, overview, sim
from pricelab.errors import AnalysisNotReady, NotFound, NotSimulated
from pricelab.explain import Explainer
from pricelab.jobs import JobManager
from pricelab.models import accuracy, forward, reverse
from pricelab.models.forward import DriversFit
from pricelab.progress import ProgressFn
from pricelab.schema import (
    AccuracyConfig,
    AccuracyResult,
    AnalysisKind,
    AnalysisState,
    BestPriceRequest,
    BestPriceResult,
    BestPriceTable,
    BestPriceTableRequest,
    CompetitorForecastConfig,
    CompetitorForecastResult,
    Dataset,
    DatasetOverview,
    DatasetSummary,
    DriversConfig,
    DriversResult,
    ExplainEstimate,
    ExplainRequest,
    ExplainResponse,
    ExplainSettings,
    ExplainStatus,
    ExportManifest,
    ImportFilePreview,
    ImportRequest,
    JobStatus,
    ProductInfo,
    ProductSeries,
    ResultBundle,
    SampleInfo,
    SimulationConfig,
    SimulationTruth,
    TableInfo,
    TableName,
    ValidationConfig,
    ValidationReport,
    ValidationResult,
    WhatIfRequest,
    WhatIfResult,
)
from pricelab.settings import Settings
from pricelab.store import Store, new_id

log = logging.getLogger(__name__)

ResultT = TypeVar("ResultT", bound=BaseModel)

ANALYSIS_KINDS: tuple[AnalysisKind, ...] = (
    "drivers",
    "accuracy",
    "competitor_forecast",
    "validation",
)
RESULT_MODELS: dict[AnalysisKind, type[BaseModel]] = {
    "drivers": DriversResult,
    "accuracy": AccuracyResult,
    "competitor_forecast": CompetitorForecastResult,
    "validation": ValidationResult,
}
AnalysisConfig = DriversConfig | AccuracyConfig | CompetitorForecastConfig | ValidationConfig
_DRIVERS_MODELS_ARTIFACT = "drivers_models"


class AppServices:
    """Everything the API needs, created once per server process."""

    def __init__(
        self,
        settings: Settings,
        *,
        jobs: JobManager | None = None,
        explainer_factory: Callable[[], Explainer] | None = None,
    ) -> None:
        self.settings = settings
        self.store = Store(settings.cache_dir)
        self.jobs = jobs or JobManager(workers=settings.job_workers)
        self.uploads_dir = settings.cache_dir / "uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self._explainer_factory = explainer_factory or (
            lambda: Explainer(model=settings.ai_model, session_cap_usd=settings.ai_session_cap_usd)
        )
        self._explainer: Explainer | None = None
        self._fits: dict[str, DriversFit] = {}
        self._lock = threading.Lock()

    def shutdown(self) -> None:
        self.jobs.shutdown()

    # ------------------------------------------------------------------ datasets

    def dataset(self, dataset_id: str) -> Dataset:
        return self.store.load_dataset(dataset_id)

    def list_datasets(self) -> list[DatasetSummary]:
        summaries = []
        for dataset_id in self.store.list_dataset_ids():
            try:
                summaries.append(self.dataset_summary(dataset_id))
            except Exception:  # one broken dataset must not hide the others
                log.exception("could not summarise dataset %s", dataset_id)
        return summaries

    def dataset_summary(self, dataset_id: str) -> DatasetSummary:
        return overview.dataset_summary(self.dataset(dataset_id), self.analysis_states(dataset_id))

    def delete_dataset(self, dataset_id: str) -> None:
        with self._lock:
            self._fits.pop(dataset_id, None)
        self.store.delete_dataset(dataset_id)

    def overview(self, dataset_id: str) -> DatasetOverview:
        return overview.dataset_overview(self.dataset(dataset_id), self.dataset_summary(dataset_id))

    def products(self, dataset_id: str) -> list[ProductInfo]:
        return overview.list_products(self.dataset(dataset_id))

    def product_series(self, dataset_id: str, product_id: str) -> ProductSeries:
        return overview.product_series(self.dataset(dataset_id), product_id)

    def truth(self, dataset_id: str) -> SimulationTruth:
        truth = self.dataset(dataset_id).truth
        if truth is None:
            raise NotSimulated("Only simulated datasets have a ground truth.")
        return truth

    def start_simulation(self, config: SimulationConfig) -> JobStatus:
        dataset_id = new_id()

        def work(progress: ProgressFn) -> str:
            dataset = sim.simulate_market(
                config,
                dataset_id=dataset_id,
                name=f"Simulated market (seed {config.seed})",
                progress=progress,
            )
            progress(0.95, "Saving the dataset")
            self.store.save_dataset(dataset)
            return dataset.id

        return self.jobs.submit("simulate", work)

    # ------------------------------------------------------------------ analyses

    def analysis_states(self, dataset_id: str) -> list[AnalysisState]:
        return [self._analysis_state(dataset_id, kind) for kind in ANALYSIS_KINDS]

    def _analysis_state(self, dataset_id: str, kind: AnalysisKind) -> AnalysisState:
        job = self.jobs.latest(dataset_id, kind)
        updated = self.store.result_updated_at(dataset_id, kind)
        if job is not None and job.state in ("queued", "running"):
            return AnalysisState(kind=kind, status="running", job_id=job.id, updated_at=updated)
        if (
            job is not None
            and job.state == "failed"
            and (updated is None or (job.finished_at is not None and job.finished_at > updated))
        ):
            return AnalysisState(
                kind=kind, status="failed", job_id=job.id, updated_at=updated, error=job.error
            )
        if updated is not None:
            return AnalysisState(
                kind=kind, status="ready", job_id=job.id if job else None, updated_at=updated
            )
        return AnalysisState(kind=kind, status="not_run", job_id=job.id if job else None)

    def start_analysis(
        self, dataset_id: str, kind: AnalysisKind, config: AnalysisConfig
    ) -> JobStatus:
        """Start an analysis job (or return the one already running for this dataset)."""
        dataset = self.dataset(dataset_id)  # fail fast (404) before queueing
        if kind == "validation" and dataset.truth is None:
            raise NotSimulated("Validation needs simulated data, where the true answers are known.")
        running = self.jobs.latest(dataset_id, kind)
        if running is not None and running.state in ("queued", "running"):
            return running

        def work(progress: ProgressFn) -> None:
            data = self.dataset(dataset_id)
            result = self._run_analysis(data, kind, config, progress)
            self.store.save_result(dataset_id, kind, result)

        return self.jobs.submit(kind, work, dataset_id=dataset_id)

    def _run_analysis(
        self, data: Dataset, kind: AnalysisKind, config: AnalysisConfig, progress: ProgressFn
    ) -> BaseModel:
        if kind == "drivers":
            fit = forward.fit_drivers(data, cast(DriversConfig, config), progress=progress)
            self.store.save_artifact(data.id, _DRIVERS_MODELS_ARTIFACT, fit.models)
            with self._lock:
                self._fits[data.id] = fit
            return fit.result
        if kind == "accuracy":
            return accuracy.run_accuracy(data, cast(AccuracyConfig, config), progress=progress)
        if kind == "competitor_forecast":
            return reverse.run_competitor_forecast(
                data, cast(CompetitorForecastConfig, config), progress=progress
            )
        drivers = self.store.load_result(data.id, "drivers", DriversResult)
        return montecarlo.run_validation(
            data, cast(ValidationConfig, config), drivers=drivers, progress=progress
        )

    def get_result(self, dataset_id: str, kind: AnalysisKind) -> BaseModel:
        self.dataset(dataset_id)  # 404 for an unknown dataset
        result = self.store.load_result(dataset_id, kind, RESULT_MODELS[kind])
        if result is None:
            label = kind.replace("_", " ")
            raise AnalysisNotReady(f"The {label} analysis has not been run on this dataset yet.")
        return result

    def drivers_fit(self, dataset_id: str) -> DriversFit:
        """The fitted drivers models, from memory or disk (409 if Drivers never ran)."""
        with self._lock:
            cached = self._fits.get(dataset_id)
        if cached is not None:
            return cached
        result = self.store.load_result(dataset_id, "drivers", DriversResult)
        models = self.store.load_artifact(dataset_id, _DRIVERS_MODELS_ARTIFACT)
        if result is None or models is None:
            raise AnalysisNotReady(
                "Run the Drivers analysis first: what-if and best price use its fitted model."
            )
        fit = DriversFit(result=result, models=models)
        with self._lock:
            self._fits[dataset_id] = fit
        return fit

    # ------------------------------------------------------------------ scenarios

    def what_if(self, dataset_id: str, request: WhatIfRequest) -> WhatIfResult:
        dataset = self.dataset(dataset_id)
        result = optimize.what_if(dataset, self.drivers_fit(dataset_id), request)
        self.store.add_what_if(dataset_id, result)
        return result

    def best_price(self, dataset_id: str, request: BestPriceRequest) -> BestPriceResult:
        dataset = self.dataset(dataset_id)
        result = optimize.best_price(dataset, self.drivers_fit(dataset_id), request)
        self.store.save_result(dataset_id, "best_price", result)
        return result

    def best_price_table(self, dataset_id: str, request: BestPriceTableRequest) -> BestPriceTable:
        dataset = self.dataset(dataset_id)
        result = optimize.best_price_table(dataset, self.drivers_fit(dataset_id), request)
        self.store.save_result(dataset_id, "best_price_table", result)
        return result

    # ------------------------------------------------------------------ imports and samples

    def import_schema(self) -> list[TableInfo]:
        return ingest.table_infos()

    def upload(
        self, filename: str, content: bytes, table: TableName, sheet: str | None
    ) -> ImportFilePreview:
        file_id = ingest.save_upload(self.uploads_dir, filename, content)
        return ingest.preview_upload(self.uploads_dir, file_id, table, sheet)

    def preview_upload(
        self, file_id: str, table: TableName, sheet: str | None
    ) -> ImportFilePreview:
        return ingest.preview_upload(self.uploads_dir, file_id, table, sheet)

    def validate_import(self, request: ImportRequest) -> ValidationReport:
        return ingest.validate_import(self.uploads_dir, request)

    def commit_import(self, request: ImportRequest) -> DatasetSummary:
        dataset = ingest.build_dataset(self.uploads_dir, request, dataset_id=new_id())
        self.store.save_dataset(dataset)
        return self.dataset_summary(dataset.id)

    def samples(self) -> list[SampleInfo]:
        return ingest.list_samples(self.settings.data_dir)

    def start_sample(self, sample_id: str) -> JobStatus:
        if sample_id not in {s.id for s in self.samples()}:
            raise NotFound(f"No sample dataset {sample_id!r}.")
        dataset_id = new_id()

        def work(progress: ProgressFn) -> str:
            dataset = ingest.load_sample(
                self.settings.data_dir, sample_id, dataset_id=dataset_id, progress=progress
            )
            progress(0.95, "Saving the dataset")
            self.store.save_dataset(dataset)
            return dataset.id

        return self.jobs.submit("load_sample", work)

    # ------------------------------------------------------------------ export and explain

    def bundle(self, dataset_id: str) -> ResultBundle:
        def load(key: str, model: type[ResultT]) -> ResultT | None:
            return self.store.load_result(dataset_id, key, model)

        return ResultBundle(
            summary=self.dataset_summary(dataset_id),
            drivers=load("drivers", DriversResult),
            accuracy=load("accuracy", AccuracyResult),
            competitor_forecast=load("competitor_forecast", CompetitorForecastResult),
            validation=load("validation", ValidationResult),
            best_price=load("best_price", BestPriceResult),
            best_price_table=load("best_price_table", BestPriceTable),
            what_ifs=self.store.load_what_ifs(dataset_id),
        )

    def export_manifest(self, dataset_id: str) -> ExportManifest:
        return export.export_manifest(self.bundle(dataset_id))

    def export_workbook(self, dataset_id: str) -> tuple[str, bytes]:
        bundle = self.bundle(dataset_id)
        return export.export_manifest(bundle).filename, export.build_workbook(bundle)

    @property
    def explainer(self) -> Explainer:
        with self._lock:
            if self._explainer is None:
                self._explainer = self._explainer_factory()
            return self._explainer

    def ai_available(self) -> bool:
        try:
            return self.explainer.status().available
        except Exception:  # the optional AI feature must never break the health check
            log.exception("AI status check failed")
            return False

    def explain_status(self) -> ExplainStatus:
        return self.explainer.status()

    def update_explain_settings(self, settings: ExplainSettings) -> ExplainStatus:
        return self.explainer.update_settings(settings)

    def estimate_explanation(self, request: ExplainRequest) -> ExplainEstimate:
        return self.explainer.estimate(request, self.bundle(request.dataset_id))

    def explain(self, request: ExplainRequest) -> ExplainResponse:
        return self.explainer.explain(request, self.bundle(request.dataset_id))
