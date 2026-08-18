"""Centralised path resolution for the project.

Paths honour the DATA_DIR / MODEL_DIR environment variables (see .env.example)
and fall back to the repository-relative defaults in configs/pipeline.yaml.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parents[2]


_ENV_PER_SUBDIR = {
    "raw": "RAW_DIR",
    "interim": "INTERIM_DIR",
    "processed": "PROCESSED_DIR",
    "external": "EXTERNAL_DIR",
}


def _resolve(subdir_key: str) -> Path:
    env_name = _ENV_PER_SUBDIR.get(subdir_key, subdir_key)
    override = os.getenv(env_name)
    if override:
        return Path(override)
    data_dir = os.getenv("DATA_DIR")
    if data_dir:
        return Path(data_dir) / subdir_key
    return REPO_ROOT / "data" / subdir_key


def raw_dir() -> Path:
    path = _resolve("raw")
    path.mkdir(parents=True, exist_ok=True)
    return path


def interim_dir() -> Path:
    path = _resolve("interim")
    path.mkdir(parents=True, exist_ok=True)
    return path


def processed_dir() -> Path:
    path = _resolve("processed")
    path.mkdir(parents=True, exist_ok=True)
    return path


def external_dir() -> Path:
    path = _resolve("external")
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir() -> Path:
    override = os.getenv("MODEL_DIR")
    path = Path(override) if override else REPO_ROOT / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def artifacts_dir() -> Path:
    """Root for trained models and explainability outputs.

    Honours ARTIFACTS_DIR so a deployment can mount them somewhere other than
    the repo (see .env.example); falls back to the repo-relative default.
    """
    override = os.getenv("ARTIFACTS_DIR")
    path = Path(override) if override else REPO_ROOT / "artifacts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def model_artifacts_dir() -> Path:
    path = artifacts_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def explainability_dir() -> Path:
    path = artifacts_dir() / "explainability"
    path.mkdir(parents=True, exist_ok=True)
    return path


def model_cards_dir() -> Path:
    path = reports_dir() / "model_cards"
    path.mkdir(parents=True, exist_ok=True)
    return path


def reports_dir() -> Path:
    path = REPO_ROOT / "reports"
    path.mkdir(parents=True, exist_ok=True)
    return path


def figures_dir() -> Path:
    path = REPO_ROOT / "reports" / "figures"
    path.mkdir(parents=True, exist_ok=True)
    return path
