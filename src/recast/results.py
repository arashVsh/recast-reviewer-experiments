from __future__ import annotations

import json
import copy
import math
import statistics
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

METRICS = (
    "roc_auc",
    "detection_accuracy",
    "clean_classifier_accuracy",
    "adversarial_classifier_accuracy",
)
GROUP_FIELDS = (
    "dataset",
    "transfer",
    "source_model",
    "target_model",
    "fraction",
    "variant",
    "attack",
)


class ResultStore:
    """One atomically replaced JSON document, also used as the resume ledger."""

    def __init__(self, aggregate_path: Path, run_dir: Path, expected_seeds: Iterable[int],
                 expected_keys: Iterable[str] | None = None):
        self.aggregate_path = aggregate_path
        self.run_dir = run_dir
        self.expected_seeds = tuple(expected_seeds)
        self.expected_keys = tuple(expected_keys) if expected_keys is not None else None
        self.run_id = run_dir.name
        self._disk_bytes = aggregate_path.read_bytes() if aggregate_path.exists() else None
        if self._disk_bytes is not None:
            # Fail visibly on corrupt data; never silently discard completed work.
            self.document = json.loads(self._disk_bytes)
            if self.document.get("schema_version") != 1 or not isinstance(self.document.get("runs"), dict):
                raise ValueError(f"Unsupported results document: {aggregate_path}")
        else:
            self.document = {"schema_version": 1, "project": "RECAST", "runs": {}}
        self.run = self.document["runs"].setdefault(self.run_id, {
            "experiments": {}, "summaries": [], "analysis": None,
        })
        # Import an older per-experiment ledger if one exists for this run.
        for path in sorted((run_dir / "evaluations").glob("*.json")):
            if path.stem not in self.run["experiments"]:
                with path.open(encoding="utf-8") as stream:
                    record = json.load(stream)
                if record.get("status") == "complete":
                    self.run["experiments"][path.stem] = record

    def completed(self, experiment_key: str) -> bool:
        return self.run["experiments"].get(experiment_key, {}).get("status") == "complete"

    def read(self, experiment_key: str) -> dict[str, Any]:
        if not self.completed(experiment_key):
            raise ValueError(f"Result is not complete: {experiment_key}")
        return dict(self.run["experiments"][experiment_key])

    def write(self, experiment_key: str, record: dict[str, Any]) -> None:
        for metric in METRICS:
            if not math.isfinite(float(record[metric])):
                raise ValueError(f"Non-finite result for {metric}")
        before = copy.deepcopy(self.document)
        payload = dict(record)
        payload["status"] = "complete"
        payload["completed_at"] = datetime.now(UTC).isoformat()
        self.run["experiments"][experiment_key] = payload
        self.run["analysis"] = None
        try:
            self.aggregate()
        except BaseException:
            self.document = before
            self.run = self.document["runs"][self.run_id]
            raise

    def records(self) -> list[dict[str, Any]]:
        return [dict(record) for _, record in sorted(self.run["experiments"].items())
                if record.get("status") == "complete" and int(record["seed"]) in self.expected_seeds]

    def _save(self) -> None:
        from .utils import atomic_json, exclusive_lock
        self.document["active_run"] = self.run_id
        self.run["expected_seeds"] = list(self.expected_seeds)
        self.run["updated_at"] = datetime.now(UTC).isoformat()
        if self.expected_keys is not None:
            missing = [key for key in self.expected_keys if not self.completed(key)]
            if missing:
                self.run["analysis"] = None
            self.run["progress"] = {
                "status": "partial" if missing else "complete",
                "expected_experiments": len(self.expected_keys),
                "completed_experiments": len(self.expected_keys) - len(missing),
                "missing_experiments": missing,
            }
        with exclusive_lock(self.aggregate_path.with_suffix(".write.lock")):
            current = self.aggregate_path.read_bytes() if self.aggregate_path.exists() else None
            if current != self._disk_bytes:
                raise RuntimeError("Results changed in another writer. Reopen the results store before retrying.")
            atomic_json(self.aggregate_path, self.document)
            self._disk_bytes = self.aggregate_path.read_bytes()

    def set_analysis(self, analysis: dict) -> None:
        self.run["analysis"] = analysis
        self._save()

    def aggregate(self) -> None:
        seed_rows = self.records()
        rows: list[dict[str, Any]] = []
        grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for item in seed_rows:
            grouped[tuple(item.get(field) for field in GROUP_FIELDS)].append(item)

        for key, items in sorted(
            grouped.items(), key=lambda pair: tuple(map(str, pair[0]))
        ):
            distinct_seeds = sorted({int(item["seed"]) for item in items})
            status = (
                "complete"
                if tuple(distinct_seeds) == tuple(sorted(self.expected_seeds))
                else "partial"
            )
            for record_type in ("mean", "std"):
                row = dict(zip(GROUP_FIELDS, key))
                row.update(
                    record_type=record_type,
                    seed="",
                    n_seeds=len(distinct_seeds),
                    status=status,
                    eval_examples=sum(
                        int(item.get("eval_examples", 0)) for item in items
                    ),
                    run_fingerprint=items[0].get("run_fingerprint", ""),
                    completed_at=max(item.get("completed_at", "") for item in items),
                )
                for metric in METRICS:
                    values = [float(item[metric]) for item in items]
                    row[metric] = (
                        statistics.fmean(values)
                        if record_type == "mean"
                        else (statistics.stdev(values) if len(values) > 1 else 0.0)
                    )
                rows.append(row)

        self.run["summaries"] = rows
        self._save()
