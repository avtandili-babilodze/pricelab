"""The background job runner: success, failure, progress and cancellation."""

from __future__ import annotations

import threading
from collections.abc import Iterator

import pytest

from pricelab.errors import InvalidInput, NotFound
from pricelab.jobs import JobManager
from pricelab.progress import ProgressFn, sub_progress


@pytest.fixture
def jobs() -> Iterator[JobManager]:
    manager = JobManager(workers=2)
    yield manager
    manager.shutdown()


def test_successful_job_reports_produced_dataset(jobs: JobManager) -> None:
    def work(progress: ProgressFn) -> str:
        progress(0.5, "halfway")
        return "newdataset1"

    status = jobs.wait(jobs.submit("simulate", work).id, timeout=5)
    assert status.state == "succeeded"
    assert status.progress == 1.0
    assert status.dataset_id == "newdataset1"
    assert status.started_at is not None
    assert status.finished_at is not None


def test_failing_job_records_the_error(jobs: JobManager) -> None:
    def work(progress: ProgressFn) -> None:
        raise InvalidInput("the data has no prices")

    status = jobs.wait(jobs.submit("drivers", work, dataset_id="ds1").id, timeout=5)
    assert status.state == "failed"
    assert status.error == "the data has no prices"
    assert status.dataset_id == "ds1"


def test_unexpected_exception_is_reported(jobs: JobManager) -> None:
    def work(progress: ProgressFn) -> None:
        raise ZeroDivisionError("oops")

    status = jobs.wait(jobs.submit("accuracy", work).id, timeout=5)
    assert status.state == "failed"
    assert status.error == (
        "An unexpected error stopped this job (ZeroDivisionError: oops). "
        "The server log has the details."
    )


def test_cancel_stops_a_running_job_at_its_next_progress_report(jobs: JobManager) -> None:
    started, release = threading.Event(), threading.Event()

    def work(progress: ProgressFn) -> None:
        started.set()
        release.wait(5)
        progress(0.9, "still going")  # raises JobCancelled

    job = jobs.submit("validation", work)
    assert started.wait(5)
    jobs.cancel(job.id)
    release.set()
    assert jobs.wait(job.id, timeout=5).state == "cancelled"


def test_progress_never_goes_backwards(jobs: JobManager) -> None:
    reported, checked = threading.Event(), threading.Event()

    def work(progress: ProgressFn) -> None:
        progress(0.6, "a")
        progress(0.3, "b")
        reported.set()
        checked.wait(5)

    job_id = jobs.submit("drivers", work).id
    assert reported.wait(5)
    status = jobs.get(job_id)
    checked.set()
    assert status.progress == 0.6
    assert status.message == "b"


def test_latest_finds_the_newest_job_of_a_kind(jobs: JobManager) -> None:
    first = jobs.submit("drivers", lambda p: None, dataset_id="ds")
    jobs.wait(first.id, timeout=5)
    second = jobs.submit("drivers", lambda p: None, dataset_id="ds")
    jobs.wait(second.id, timeout=5)
    latest = jobs.latest("ds", "drivers")
    assert latest is not None
    assert latest.id == second.id
    assert jobs.latest("ds", "accuracy") is None


def test_unknown_job_is_not_found(jobs: JobManager) -> None:
    with pytest.raises(NotFound):
        jobs.get("nope")


def test_sub_progress_maps_onto_a_slice() -> None:
    calls: list[tuple[float, str]] = []
    inner = sub_progress(lambda f, m: calls.append((f, m)), 0.2, 0.6)
    inner(0.0, "start")
    inner(0.5, "mid")
    inner(2.0, "clipped")
    assert calls == [(0.2, "start"), (0.4, "mid"), (0.6, "clipped")]
    with pytest.raises(ValueError, match="slice"):
        sub_progress(lambda f, m: None, 0.8, 0.2)
