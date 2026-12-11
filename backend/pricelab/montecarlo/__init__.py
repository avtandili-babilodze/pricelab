"""Validation against the simulator's truth and the Monte Carlo study (PLAN 7.6). Owner: track 1.

- `validation`: `run_validation` (single-dataset truth vs. estimate, then the Monte Carlo).
- `scenarios`: the censoring / endogeneity / combined scenarios and what theory expects.
- `worker`: one replication (simulate a market, fit the models), run in parallel processes.
- `summary`: bias, RMSE, coverage, pass criteria and checks.
- `cli`: `python -m pricelab.montecarlo.cli` runs the default study and saves it as JSON.
"""

from __future__ import annotations

from pricelab.montecarlo.validation import run_validation

__all__ = ["run_validation"]
