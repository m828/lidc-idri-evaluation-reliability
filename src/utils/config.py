"""YAML configuration helpers."""

from __future__ import annotations

import os
from typing import Dict

import yaml


def load_yaml(path: str) -> Dict:
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config is not a mapping: {path}")
    return data


def merge_configs(base: Dict, override: Dict) -> Dict:
    merged = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_configs(merged[key], val)
        else:
            merged[key] = val
    return merged


def resolve_path(path: str) -> str:
    if not path:
        return path
    if os.path.isabs(path):
        return path
    return os.path.abspath(path)


def to_jsonable(payload):
    def convert(v):
        if hasattr(v, "item"):
            return v.item()
        if isinstance(v, dict):
            return {k: convert(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [convert(x) for x in v]
        if isinstance(v, (set, frozenset)):
            return sorted(convert(x) for x in v)
        return v

    return convert(payload)
