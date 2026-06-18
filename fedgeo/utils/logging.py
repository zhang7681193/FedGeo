"""CSV and array logging helpers."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


class CSVLogger:
    """Append dictionaries to a CSV file, creating the header on first write."""

    def __init__(self, path: str | Path, fieldnames: Sequence[str] | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = list(fieldnames) if fieldnames is not None else None

    def log(self, row: Mapping[str, Any]) -> None:
        clean_row = {key: _csv_value(value) for key, value in row.items()}
        if self.fieldnames is None:
            self.fieldnames = list(clean_row.keys())
        exists = self.path.exists()
        with self.path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.fieldnames, extrasaction="ignore")
            if not exists:
                writer.writeheader()
            writer.writerow(clean_row)


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value)
    if isinstance(value, np.ndarray):
        return json.dumps(value.tolist())
    return value


def save_matrix(path: str | Path, matrix: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.save(path, matrix)
