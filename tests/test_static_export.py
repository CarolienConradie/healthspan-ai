"""The static dashboard's JSON: current, aggregate-only, and equal to the API.

The first two run in CI, which has no data: the export is committed, so CI can
still check it is not stale relative to the code and carries nothing finer than
a table cell. The last needs the data and proves the files are the live API's
own responses.
"""

from __future__ import annotations

import json
import math

import pytest

from app.backend import static_export as se
from src.analysis.eda import MIN_RELIABLE_N
from tests.conftest import requires_artifacts


def test_committed_export_is_current():
    assert se.check() == []


def test_every_frontend_route_is_exported():
    for route in se.ROUTES:
        assert se.output_path(route).is_file(), route
    assert se.output_path("/api/dataset/by_sex").relative_to(se.OUT_DIR).as_posix() == (
        "api/dataset/by_sex.json"
    )


def test_fingerprint_covers_the_response_code():
    names = {p.relative_to(se.REPO_ROOT).as_posix() for p in se.source_files()}
    for required in (
        "app/backend/main.py",
        "app/backend/explorer_data.py",
        "app/backend/findings.py",
        "app/backend/content.py",
        "app/backend/static_export.py",
        "src/analysis/eda.py",
        "configs/pipeline.yaml",
    ):
        assert required in names, required


# ------------------------------------------------------------------ audit


def test_audit_accepts_aggregates():
    payload = [
        {"value": "20-29", "n": 659, "weighted_n": 1.2e7, "estimate": 9.1, "suppressed": False},
        {"value": 11, "n": 1, "weighted_n": None, "estimate": None, "suppressed": True},
    ]
    assert se.audit("/api/explorer", payload) == []


@pytest.mark.parametrize(
    "payload, reason",
    [
        ({"rows": [{"SEQN": 31127, "phq": 12}]}, "respondent identifier"),
        ({"sources": ["/Users/someone/repo/data.parquet"]}, "filesystem path"),
        ({"sources": ["C:\\repo\\data.parquet"]}, "filesystem path"),
        ({"test_prob": [0.1] * (se.MAX_NUMERIC_ARRAY + 1)}, "array"),
        ([{"x": 1}] * (se.MAX_RECORDS + 1), "records"),
        ({"n": MIN_RELIABLE_N - 1, "estimate": 0.0}, "not suppressed"),
        # Suppressed, but a one-person cell's weighted total is that person's weight.
        (
            {"n": 1, "suppressed": True, "estimate": None, "weighted_n": 21875.3},
            "carries ['weighted_n']",
        ),
    ],
)
def test_audit_refuses_person_level_data(payload, reason):
    problems = se.audit("/api/x", payload)
    assert any(reason in p for p in problems), problems


def test_committed_files_pass_the_audit():
    for route in se.ROUTES:
        assert se.audit(route, json.loads(se.output_path(route).read_text())) == []


# ------------------------------------------------------------- live API


@requires_artifacts
def test_export_equals_the_live_api():
    """Each file holds what the API serves today.

    Fails locally when the data or models were rebuilt without re-exporting,
    which the CI check cannot see. Numbers are compared to 1e-9, not byte for
    byte: a newer numpy or pandas sums in a different order and moves the
    sixteenth digit, which is not a stale export.
    """
    from fastapi.testclient import TestClient

    from app.backend.main import app

    with TestClient(app) as client:
        for route in se.ROUTES:
            served = client.get(route).json()
            saved = json.loads(se.output_path(route).read_text())
            assert _differences(served, saved) == [], (
                f"{route} differs from the export — run `make static-data`"
            )


def _differences(served, saved, path="") -> list[str]:
    """Paths where two JSON values differ; floats count as equal to 1e-9."""
    if isinstance(served, dict) and isinstance(saved, dict):
        if served.keys() != saved.keys():
            return [f"{path}: keys {sorted(served.keys() ^ saved.keys())}"]
        return [d for k in served for d in _differences(served[k], saved[k], f"{path}.{k}")]
    if isinstance(served, list) and isinstance(saved, list):
        if len(served) != len(saved):
            return [f"{path}: length {len(served)} != {len(saved)}"]
        return [d for i, (a, b) in enumerate(zip(served, saved, strict=True)) for d in _differences(a, b, f"{path}[{i}]")]
    if isinstance(served, float) or isinstance(saved, float):
        if isinstance(served, (int, float)) and isinstance(saved, (int, float)) and math.isclose(served, saved, rel_tol=1e-9, abs_tol=1e-12):
            return []
    elif served == saved:
        return []
    return [f"{path}: {served!r} != {saved!r}"]
