"""Shared data file path helpers."""

from __future__ import annotations

from pathlib import Path

from src.utils.config import Cycle
from src.utils.paths import interim_dir, processed_dir, raw_dir


def raw_file(cycle: Cycle, stem: str) -> Path:
    return raw_dir() / cycle.label / f"{cycle.file_name(stem)}.XPT"


def manifest_path() -> Path:
    return raw_dir() / "manifest.json"


def interim_file(cycle: Cycle) -> Path:
    return interim_dir() / f"cleaned_{cycle.suffix}.parquet"


def processed_dataset() -> Path:
    return processed_dir() / "analytical_dataset.parquet"


def processed_metadata() -> Path:
    return processed_dir() / "dataset_metadata.json"


def missingness_report() -> Path:
    return processed_dir() / "missingness_report.csv"


def leakage_report() -> Path:
    return processed_dir() / "leakage_audit.json"
