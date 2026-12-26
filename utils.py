import json
from pathlib import Path
import os
from datetime import datetime

def _load_json(path: str | Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def _save_json(path: str | Path, data):
    with open(path, "w") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def _get_free_index(data: list[int]) -> int:
    index = 0
    while index in data:
        index += 1
    return index

def _make_list_from_dict(data: dict) -> list[dict]:
    prepare_data = []
    for data in data.values():
        for value in data.values():
            steps = value if isinstance(value, list) else [value]
            prepare_data.extend(steps)
    return prepare_data

def _now() -> str:
    now = datetime.now().astimezone()
    return now.isoformat(timespec="seconds")