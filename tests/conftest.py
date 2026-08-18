"""Shared fixtures and environment guards.

Parts of this suite exercise the real NHANES pipeline: the processed dataset is
hundreds of megabytes and the trained artifacts are produced by a run that takes
minutes, so neither is committed. CI therefore has neither.

Those tests used to fail there rather than skip, which is why the build had been
red since the first commit — the failure carried no information, and it masked
real regressions. They now skip with a reason, and the tests that need nothing
but code (unit tests, the synthetic pipeline smoke test) still run and still
gate the build.
"""

from __future__ import annotations

import pytest

from src.data.files import processed_dataset
from src.utils.paths import model_artifacts_dir, reports_dir


def _has_dataset() -> bool:
    return processed_dataset().exists()


def _has_artifacts() -> bool:
    required = [
        model_artifacts_dir() / "metrics.json",
        model_artifacts_dir() / "logistic_female_calibrated.joblib",
        model_artifacts_dir() / "logistic_male_calibrated.joblib",
        reports_dir() / "eda" / "eda_summary.json",
    ]
    return all(path.exists() for path in required)


requires_dataset = pytest.mark.skipif(
    not _has_dataset(),
    reason="processed dataset not built — run `healthspan-build`",
)

requires_artifacts = pytest.mark.skipif(
    not (_has_dataset() and _has_artifacts()),
    reason="trained artifacts not present — run `healthspan-train` and friends",
)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "requires_dataset: needs data/processed/analytical_dataset.parquet"
    )
    config.addinivalue_line(
        "markers", "requires_artifacts: needs the trained model artifacts"
    )
