"""Market simulator with known ground truth (PLAN section 6). Owner: track 1 (science).

`simulate_market(config, dataset_id=, name=, progress=) -> Dataset` is the public entry point;
the demand equation and the behaviour of every shop are documented in `sim.market` and
`sim.pricing`, the constants in `sim.defaults`.
"""

from __future__ import annotations

from pricelab.sim.market import simulate_market

__all__ = ["simulate_market"]
