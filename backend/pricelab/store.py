"""On-disk storage of datasets, analysis results and fitted models, under `data/cache/`.

Layout, per dataset:

    data/cache/datasets/<id>/
        meta.json                  id, name, source, created_at, frequency, notes
        own_sales.parquet          the four input tables (competitor_prices only if present)
        products.parquet
        calendar.parquet
        competitor_prices.parquet
        truth.json                 simulated data only: the true parameters
        true_demand.parquet        simulated data only: demand before the stock cap
        results/<key>.json         latest result of each analysis (pydantic JSON)
        artifacts/<name>.joblib    fitted model objects (e.g. the drivers models)

Parquet keeps dtypes exactly (dates stay dates), and JSON results are validated against their
pydantic models when loaded, so a stale or corrupted file fails loudly.
"""

from __future__ import annotations

import json
import shutil
import threading
import uuid
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar

import joblib
import pandas as pd
from pydantic import BaseModel, TypeAdapter

from pricelab.errors import NotFound
from pricelab.schema.scenarios import WhatIfResult
from pricelab.schema.simulation import SimulationTruth
from pricelab.schema.tables import Dataset

ModelT = TypeVar("ModelT", bound=BaseModel)

_TABLE_FILES = ("own_sales", "products", "calendar", "competitor_prices", "true_demand")
_WHAT_IFS_KEPT = 10
_WHAT_IF_LIST = TypeAdapter(list[WhatIfResult])


def new_id() -> str:
    return uuid.uuid4().hex[:12]


class Store:
    """Datasets and their results. Thread-safe; keeps a few datasets loaded in memory."""

    def __init__(self, root: Path, *, memory_slots: int = 4) -> None:
        self.root = root / "datasets"
        self.root.mkdir(parents=True, exist_ok=True)
        self._memory: OrderedDict[str, Dataset] = OrderedDict()
        self._memory_slots = memory_slots
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ datasets

    def _dir(self, dataset_id: str) -> Path:
        if not dataset_id.isalnum():
            raise NotFound(f"No dataset with id {dataset_id!r}.")
        return self.root / dataset_id

    def exists(self, dataset_id: str) -> bool:
        return dataset_id.isalnum() and (self._dir(dataset_id) / "meta.json").is_file()

    def save_dataset(self, dataset: Dataset) -> None:
        dataset.check()
        folder = self._dir(dataset.id)
        folder.mkdir(parents=True, exist_ok=True)
        for name in _TABLE_FILES:
            frame = getattr(dataset, name)
            if frame is not None:
                frame.to_parquet(folder / f"{name}.parquet", index=False)
        if dataset.truth is not None:
            (folder / "truth.json").write_text(dataset.truth.model_dump_json(indent=2), "utf-8")
        meta = {
            "id": dataset.id,
            "name": dataset.name,
            "source": dataset.source,
            "created_at": dataset.created_at.isoformat(),
            "frequency": dataset.frequency,
            "notes": dataset.notes,
            "price_unit": dataset.price_unit,
            "currency": dataset.currency,
        }
        # meta.json is written last: its presence marks a complete dataset.
        (folder / "meta.json").write_text(json.dumps(meta, indent=2), "utf-8")
        with self._lock:
            self._remember(dataset)

    def load_dataset(self, dataset_id: str) -> Dataset:
        with self._lock:
            if dataset_id in self._memory:
                self._memory.move_to_end(dataset_id)
                return self._memory[dataset_id]
        if not self.exists(dataset_id):
            raise NotFound(f"No dataset with id {dataset_id!r}.")
        folder = self._dir(dataset_id)
        meta = json.loads((folder / "meta.json").read_text("utf-8"))
        frames: dict[str, pd.DataFrame | None] = {
            name: pd.read_parquet(path) if (path := folder / f"{name}.parquet").is_file() else None
            for name in _TABLE_FILES
        }
        truth_path = folder / "truth.json"
        dataset = Dataset(
            id=meta["id"],
            name=meta["name"],
            source=meta["source"],
            created_at=datetime.fromisoformat(meta["created_at"]),
            frequency=meta["frequency"],
            notes=meta.get("notes", []),
            **_price_meta(meta),
            own_sales=_required(frames["own_sales"], "own_sales"),
            products=_required(frames["products"], "products"),
            calendar=_required(frames["calendar"], "calendar"),
            competitor_prices=frames["competitor_prices"],
            true_demand=frames["true_demand"],
            truth=(
                SimulationTruth.model_validate_json(truth_path.read_text("utf-8"))
                if truth_path.is_file()
                else None
            ),
        )
        with self._lock:
            self._remember(dataset)
        return dataset

    def list_dataset_ids(self) -> list[str]:
        """Ids of all complete datasets, newest first."""
        metas = [json.loads(path.read_text("utf-8")) for path in self.root.glob("*/meta.json")]
        metas.sort(key=lambda m: m["created_at"], reverse=True)
        return [m["id"] for m in metas]

    def delete_dataset(self, dataset_id: str) -> None:
        if not self.exists(dataset_id):
            raise NotFound(f"No dataset with id {dataset_id!r}.")
        with self._lock:
            self._memory.pop(dataset_id, None)
        shutil.rmtree(self._dir(dataset_id))

    def _remember(self, dataset: Dataset) -> None:
        self._memory[dataset.id] = dataset
        self._memory.move_to_end(dataset.id)
        while len(self._memory) > self._memory_slots:
            self._memory.popitem(last=False)

    # ------------------------------------------------------------------ results

    def save_result(self, dataset_id: str, key: str, result: BaseModel) -> None:
        path = self._dir(dataset_id) / "results" / f"{key}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(result.model_dump_json(), "utf-8")
        tmp.replace(path)  # atomic: readers never see a half-written file

    def load_result(self, dataset_id: str, key: str, model: type[ModelT]) -> ModelT | None:
        path = self._dir(dataset_id) / "results" / f"{key}.json"
        if not path.is_file():
            return None
        return model.model_validate_json(path.read_text("utf-8"))

    def result_updated_at(self, dataset_id: str, key: str) -> datetime | None:
        path = self._dir(dataset_id) / "results" / f"{key}.json"
        if not path.is_file():
            return None
        return datetime.fromtimestamp(path.stat().st_mtime).astimezone()

    def add_what_if(self, dataset_id: str, result: WhatIfResult) -> None:
        """Keep the most recent what-if results (newest first) for Export and Explain."""
        with self._lock:
            recent = [result, *self.load_what_ifs(dataset_id)][:_WHAT_IFS_KEPT]
            path = self._dir(dataset_id) / "results" / "what_ifs.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(_WHAT_IF_LIST.dump_json(recent))

    def load_what_ifs(self, dataset_id: str) -> list[WhatIfResult]:
        path = self._dir(dataset_id) / "results" / "what_ifs.json"
        if not path.is_file():
            return []
        return _WHAT_IF_LIST.validate_json(path.read_bytes())

    # ------------------------------------------------------------------ fitted objects

    def save_artifact(self, dataset_id: str, name: str, obj: Any) -> None:
        path = self._dir(dataset_id) / "artifacts" / f"{name}.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(obj, path)

    def load_artifact(self, dataset_id: str, name: str) -> Any | None:
        path = self._dir(dataset_id) / "artifacts" / f"{name}.joblib"
        return joblib.load(path) if path.is_file() else None


def _required(frame: pd.DataFrame | None, name: str) -> pd.DataFrame:
    if frame is None:
        raise NotFound(f"Dataset is incomplete: {name}.parquet is missing.")
    return frame


def _price_meta(meta: dict) -> dict:
    """`price_unit` and `currency` from meta.json, inferred for datasets saved before they existed.

    Older saves have neither key: the real sample was always in shares of the list price, the
    simulator always in lari, and uploads had no currency setting (the UI showed lari).
    """
    if "price_unit" in meta:
        return {"price_unit": meta["price_unit"], "currency": meta.get("currency")}
    if meta.get("source") == "sample":
        return {"price_unit": "share_of_list_price", "currency": None}
    return {"price_unit": "currency", "currency": "GEL"}
