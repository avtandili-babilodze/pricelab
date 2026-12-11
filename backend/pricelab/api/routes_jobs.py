"""Background jobs: poll their status or cancel them."""

from __future__ import annotations

from fastapi import APIRouter

from pricelab.api.common import errors
from pricelab.api.deps import Services
from pricelab.schema import JobStatus

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.get(
    "",
    operation_id="list_jobs",
    response_model=list[JobStatus],
    summary="All jobs of this server session, newest first",
)
def list_jobs(services: Services) -> list[JobStatus]:
    return services.jobs.list()


@router.get(
    "/{job_id}",
    operation_id="get_job",
    response_model=JobStatus,
    summary="A job's state and progress (poll until the state is final)",
    responses=errors(404),
)
def get_job(job_id: str, services: Services) -> JobStatus:
    return services.jobs.get(job_id)


@router.post(
    "/{job_id}/cancel",
    operation_id="cancel_job",
    response_model=JobStatus,
    summary="Ask a job to stop (it stops at its next progress report)",
    responses=errors(404),
)
def cancel_job(job_id: str, services: Services) -> JobStatus:
    return services.jobs.cancel(job_id)
