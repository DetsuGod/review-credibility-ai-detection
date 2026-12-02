"""Load YAML configuration and reproducibility seeds."""
from pathlib import Path
from typing import Any

import yaml

from .paths import CONFIG


def load_config(name: str) -> dict[str, Any]:
    path = Path(name)
    if not path.suffix:
        path = path.with_suffix(".yaml")
    if not path.is_absolute():
        path = CONFIG / path
    if not path.exists():
        raise FileNotFoundError(f"Configuration not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def seed() -> int:
    return int(load_config("seeds.yaml")["default"])


def stability_seeds() -> list[int]:
    return [int(value) for value in load_config("seeds.yaml")["stability"]]
