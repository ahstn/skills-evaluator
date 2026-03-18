from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from skills_evaluator.models import SplitName, TaskDataset, TaskExample


def _normalize_payload(raw: Any) -> dict[str, Any]:
    if isinstance(raw, list):
        return {"tasks": raw}
    if isinstance(raw, dict) and "tasks" in raw:
        return raw
    raise ValueError("Task dataset must be a list of tasks or an object with a 'tasks' key")


def load_task_dataset(path: Path) -> TaskDataset:
    path = path.resolve()
    text = path.read_text(encoding="utf-8")

    if path.suffix.lower() in {".yaml", ".yml"}:
        payload = yaml.safe_load(text)
    elif path.suffix.lower() == ".json":
        payload = json.loads(text)
    else:
        raise ValueError("Task dataset must be .json, .yaml, or .yml")

    normalized = _normalize_payload(payload)
    return TaskDataset.model_validate(normalized)


def write_task_dataset(dataset: TaskDataset, path: Path) -> None:
    path = path.resolve()
    payload = dataset.model_dump(mode="json")

    if path.suffix.lower() in {".yaml", ".yml"}:
        path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    elif path.suffix.lower() == ".json":
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    else:
        raise ValueError("Task dataset output must be .json, .yaml, or .yml")


def subset_by_splits(dataset: TaskDataset, splits: list[SplitName]) -> TaskDataset:
    allowed = set(splits)
    return TaskDataset(tasks=[task for task in dataset.tasks if task.split in allowed])


def split_summary(dataset: TaskDataset) -> dict[str, int]:
    counts = {split.value: 0 for split in SplitName}
    for task in dataset.tasks:
        counts[task.split.value] += 1
    return counts


def from_examples(tasks: list[TaskExample]) -> TaskDataset:
    return TaskDataset(tasks=tasks)
