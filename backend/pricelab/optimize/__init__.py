"""What-if engine and best-price optimiser (PLAN 7.4, 7.5). Owner: track 6."""

from __future__ import annotations

from pricelab.models.forward import DriversFit
from pricelab.schema import (
    BestPriceRequest,
    BestPriceResult,
    BestPriceTable,
    BestPriceTableRequest,
    Dataset,
    WhatIfRequest,
    WhatIfResult,
)


def what_if(dataset: Dataset, fit: DriversFit, request: WhatIfRequest) -> WhatIfResult:
    raise NotImplementedError("track 6")


def best_price(dataset: Dataset, fit: DriversFit, request: BestPriceRequest) -> BestPriceResult:
    raise NotImplementedError("track 6")


def best_price_table(
    dataset: Dataset, fit: DriversFit, request: BestPriceTableRequest
) -> BestPriceTable:
    raise NotImplementedError("track 6")
