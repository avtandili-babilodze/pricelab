"""Progress reporting for long-running work (simulation, model fitting, Monte Carlo).

Every long-running service function takes a `progress` argument with this signature:

    progress(fraction: float, message: str) -> None

`fraction` goes from 0.0 to 1.0. The background job runner passes a callback that records the
progress for the frontend to poll, and that raises `JobCancelled` when the user has cancelled the
job: so calling `progress(...)` regularly is also how a job notices a cancellation. Code that is
not run as a job simply uses `noop_progress`.
"""

from __future__ import annotations

from collections.abc import Callable

ProgressFn = Callable[[float, str], None]


class JobCancelled(Exception):
    """Raised from a progress callback when the user cancels the job."""


def noop_progress(fraction: float, message: str) -> None:
    """A progress callback that ignores everything."""


def sub_progress(progress: ProgressFn, start: float, end: float) -> ProgressFn:
    """Map a sub-task's 0..1 progress onto the [start, end] slice of a parent task.

    Example: a job that simulates (first 20%) and then fits (remaining 80%) passes
    `sub_progress(progress, 0.0, 0.2)` to the simulator and `sub_progress(progress, 0.2, 1.0)`
    to the fitting code.
    """
    if not 0.0 <= start <= end <= 1.0:
        raise ValueError(f"invalid progress slice [{start}, {end}]")

    def scaled(fraction: float, message: str) -> None:
        clipped = min(max(fraction, 0.0), 1.0)
        progress(start + (end - start) * clipped, message)

    return scaled
