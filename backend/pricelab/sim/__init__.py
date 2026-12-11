"""Market simulator with known ground truth (PLAN section 6). Owner: track 1 (science)."""

from __future__ import annotations

from pricelab.progress import ProgressFn, noop_progress
from pricelab.schema import Dataset, SimulationConfig


def simulate_market(
    config: SimulationConfig,
    *,
    dataset_id: str,
    name: str = "Simulated market",
    progress: ProgressFn = noop_progress,
) -> Dataset:
    """Simulate a market and return it as a `Dataset` with `source="simulated"`.

    The dataset has all four tables (competitor_prices may be absent if the config has no
    competitors), `truth` filled with every true parameter, and `true_demand` with the demand
    before the stock cap. The same config (including the seed) always gives identical output.
    """
    raise NotImplementedError("track 1: simulator")
