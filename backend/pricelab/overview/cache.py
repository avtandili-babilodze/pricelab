"""A small cache of results derived from a dataset (quality report, KPIs, ...).

Datasets are never modified after they are built, and the store hands out the same object for
as long as it keeps a dataset in memory, so a result computed once can be reused. An entry is
valid only for the *same* sales table object (checked through a weak reference, so the cache
never keeps a dataset alive and never confuses a rebuilt dataset with an old one).
"""

from __future__ import annotations

import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable

from pricelab.schema import Dataset

_SLOTS = 16
_lock = threading.Lock()
_entries: OrderedDict[tuple[str, str], tuple[weakref.ref, object]] = OrderedDict()


def cached[T](dataset: Dataset, name: str, compute: Callable[[], T]) -> T:
    """`compute()` for this dataset, reusing the last result for the same dataset object."""
    key = (name, dataset.id)
    with _lock:
        entry = _entries.get(key)
        if entry is not None and entry[0]() is dataset.own_sales:
            _entries.move_to_end(key)
            return entry[1]  # type: ignore[return-value]
    value = compute()
    with _lock:
        _entries[key] = (weakref.ref(dataset.own_sales), value)
        _entries.move_to_end(key)
        while len(_entries) > _SLOTS:
            _entries.popitem(last=False)
    return value


def clear() -> None:
    with _lock:
        _entries.clear()
