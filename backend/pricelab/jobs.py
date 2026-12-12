"""Background job runner: long-running work runs in a thread pool and reports progress.

The API starts a job and immediately returns its `JobStatus`; the frontend polls
`GET /api/jobs/{id}` until the job is finished. Work functions receive a `progress` callback (see
`pricelab.progress`) that records progress and raises `JobCancelled` once the user cancels.

Threads (not processes) keep the design simple: numpy, scipy and LightGBM release the GIL in
their heavy numerical loops, so a fitting job does not freeze the web server.
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime

from pricelab.errors import NotFound, PriceLabError
from pricelab.progress import JobCancelled, ProgressFn
from pricelab.schema.jobs import JobKind, JobState, JobStatus

log = logging.getLogger(__name__)

JobFn = Callable[[ProgressFn], str | None]
"""Work function. It may return a dataset id, which becomes the job's `dataset_id` (used by
jobs that create a dataset)."""

FINAL_STATES: frozenset[JobState] = frozenset({"succeeded", "failed", "cancelled"})


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass
class _Job:
    status: JobStatus
    cancel_requested: threading.Event = field(default_factory=threading.Event)
    future: Future[None] | None = None


class JobManager:
    """Runs jobs and keeps their status in memory (jobs do not survive a server restart)."""

    def __init__(self, workers: int = 2) -> None:
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="pricelab-job")
        self._jobs: dict[str, _Job] = {}
        self._lock = threading.Lock()

    def submit(self, kind: JobKind, fn: JobFn, *, dataset_id: str | None = None) -> JobStatus:
        job_id = uuid.uuid4().hex[:12]
        job = _Job(
            JobStatus(
                id=job_id,
                kind=kind,
                state="queued",
                progress=0.0,
                message="Queued",
                dataset_id=dataset_id,
                created_at=_now(),
            )
        )
        with self._lock:
            self._jobs[job_id] = job
        job.future = self._pool.submit(self._run, job, fn)
        return self.get(job_id)

    def get(self, job_id: str) -> JobStatus:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise NotFound(f"No job with id {job_id!r}.")
            return job.status.model_copy()

    def list(self) -> list[JobStatus]:
        with self._lock:  # dicts keep insertion order, so reversing gives newest first
            return [job.status.model_copy() for job in reversed(self._jobs.values())]

    def latest(self, dataset_id: str, kind: JobKind) -> JobStatus | None:
        """The most recent job of this kind for this dataset, if any."""
        matches = [s for s in self.list() if s.dataset_id == dataset_id and s.kind == kind]
        return matches[0] if matches else None

    def cancel(self, job_id: str) -> JobStatus:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise NotFound(f"No job with id {job_id!r}.")
            if job.status.state in FINAL_STATES:
                return job.status.model_copy()
            job.cancel_requested.set()
            if job.future is not None and job.future.cancel():
                self._finish(job, "cancelled", message="Cancelled before it started")
        return self.get(job_id)

    def wait(self, job_id: str, timeout: float | None = None) -> JobStatus:
        """Block until the job is finished (for tests and scripts)."""
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise NotFound(f"No job with id {job_id!r}.")
        if job.future is not None:
            job.future.exception(timeout=timeout)
        return self.get(job_id)

    def shutdown(self) -> None:
        with self._lock:
            jobs = list(self._jobs.values())
        for job in jobs:
            job.cancel_requested.set()
        self._pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ internals

    def _run(self, job: _Job, fn: JobFn) -> None:
        with self._lock:
            if job.cancel_requested.is_set():
                self._finish(job, "cancelled", message="Cancelled")
                return
            job.status.state = "running"
            job.status.started_at = _now()
            job.status.message = "Starting"

        def progress(fraction: float, message: str) -> None:
            if job.cancel_requested.is_set():
                raise JobCancelled
            with self._lock:
                # Progress never goes backwards, even if a sub-task reports out of order.
                job.status.progress = max(job.status.progress, min(max(fraction, 0.0), 1.0))
                job.status.message = message

        try:
            produced_id = fn(progress)
        except JobCancelled:
            with self._lock:
                self._finish(job, "cancelled", message="Cancelled")
        except PriceLabError as exc:
            with self._lock:
                self._finish(job, "failed", message="Failed", error=exc.message)
        except Exception as exc:
            log.exception("job %s (%s) failed", job.status.id, job.status.kind)
            with self._lock:
                self._finish(job, "failed", message="Failed", error=unexpected_error(exc))
        else:
            with self._lock:
                if produced_id is not None:
                    job.status.dataset_id = produced_id
                job.status.progress = 1.0
                self._finish(job, "succeeded", message="Done")

    @staticmethod
    def _finish(job: _Job, state: JobState, *, message: str, error: str | None = None) -> None:
        """Mark a job as finished. The caller holds the lock."""
        job.status.state = state
        job.status.message = message
        job.status.error = error
        job.status.finished_at = _now()


def unexpected_error(exc: BaseException) -> str:
    """The message of a job stopped by a bug (not a `PriceLabError`): plain words first, then the
    technical detail, which is what a bug report needs."""
    detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
    return f"An unexpected error stopped this job ({detail}). The server log has the details."
