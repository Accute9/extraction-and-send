"""Load config.yaml once, resolved relative to the repo root."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = REPO_ROOT / "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def reference_date(config: dict) -> date:
    return date.fromisoformat(config["generation"]["reference_date"])


def resolve_path(config: dict, key: str) -> Path:
    return REPO_ROOT / config["paths"][key]
