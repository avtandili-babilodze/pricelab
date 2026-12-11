"""Feature engineering shared by all models (PLAN 5.1 derived features). Owner: track 1.

- `calendar`: event exposure with pre-event build-up, yearly Fourier terms, day of week. The
  simulator uses the same functions, so simulated demand is exactly representable.
- `design`: `learn_feature_spec` (learn reference prices, thresholds and the supported terms
  from a training history) and `build_design` (scenario table -> design matrix).
- `derived`: `derived_features`, a readable table of the PLAN 5.1 features (discount depth,
  competitor gap, days to the next event, ...) for any model that wants them.
"""

from __future__ import annotations

from pricelab.features.calendar import (
    BUILD_UP_DAYS,
    EventCalendar,
    day_numbers,
    event_exposure,
    extended_calendar,
    fourier_terms,
    weekday,
)
from pricelab.features.derived import derived_features
from pricelab.features.design import (
    Design,
    FeatureSpec,
    build_design,
    learn_feature_spec,
    product_codes,
)

__all__ = [
    "BUILD_UP_DAYS",
    "Design",
    "EventCalendar",
    "FeatureSpec",
    "build_design",
    "day_numbers",
    "derived_features",
    "event_exposure",
    "extended_calendar",
    "fourier_terms",
    "learn_feature_spec",
    "product_codes",
    "weekday",
]
