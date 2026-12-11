"""Background jobs: anything that takes more than a second runs as a job the frontend polls."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field

from pricelab.schema.common import ApiModel

JobKind = Literal[
    "simulate",
    "load_sample",
    "drivers",
    "accuracy",
    "competitor_forecast",
    "validation",
]
JobState = Literal["queued", "running", "succeeded", "failed", "cancelled"]


class JobStatus(ApiModel):
    """Poll `GET /api/jobs/{id}` until `state` is final (succeeded, failed or cancelled).

    For `simulate` and `load_sample`, `dataset_id` is the *new* dataset once the job succeeds.
    For analyses it is the dataset being analysed; fetch the result from the analysis endpoint.
    """

    id: str
    kind: JobKind
    state: JobState
    progress: float = Field(ge=0, le=1)
    message: str = ""
    dataset_id: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None
