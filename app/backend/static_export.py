"""Export every read-only API response as JSON, for a dashboard with no server.

The public demo is a static site: a free host that serves files, with no API to
wake from sleep. Every page except the What-if form only ever reads, so each of
those reads can be answered by a file written ahead of time. This module writes
those files.

It asks the API itself, through FastAPI's TestClient, rather than calling the
helpers underneath. The bytes a static page reads are then the bytes the live
API serves — same routes, same serialisation, same 503 if an artifact is
missing — so the two cannot drift by construction.

Only aggregates leave this module. Every payload passes ``audit`` before it is
written, which refuses respondent identifiers, filesystem paths, per-person
arrays and unsuppressed small cells. NHANES is public-use data, but a public
page has no reason to carry anything finer than a table cell.

The data and models are not committed, so neither CI nor Vercel can regenerate
the files; they are committed instead, alongside a manifest. ``--check`` is the
CI half: it fails when the code that produces the responses has changed since
the export, when a route was added or removed, or when a file was edited by
hand. It cannot tell whether the *data* moved, which is what the Makefile's
file targets are for.

    python -m app.backend.static_export          # write app/frontend/public/data
    python -m app.backend.static_export --check  # verify the committed export
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
import warnings
from collections.abc import Iterator
from pathlib import Path

from src.analysis.eda import MIN_RELIABLE_N
from src.utils.paths import REPO_ROOT

# Every GET route the frontend reads, in api.ts order. /api/predict is a POST
# and needs the server (SHAP, percentile, interval); the What-if page scores in
# the browser instead. /api/figures is not read by any page.
ROUTES: tuple[str, ...] = (
    "/api/dataset",
    "/api/dataset/by_sex",
    "/api/explorer",
    "/api/models/metrics",
    "/api/models/summary",
    "/api/models/fairness",
    "/api/models/importance",
    "/api/predict/personas",
    "/api/findings",
    "/api/research",
    "/api/methodology",
    "/api/ethics",
)

OUT_DIR = REPO_ROOT / "app" / "frontend" / "public" / "data"
MANIFEST = OUT_DIR / "manifest.json"

# The response-producing code starts here; its in-repo import closure is
# fingerprinted. Configs are read at request time rather than imported, and
# decide which cycles are analytic, so they count as code too.
_ENTRY = REPO_ROOT / "app" / "backend" / "main.py"
_CONFIGS = ("configs/pipeline.yaml", "configs/variables.yaml")

# A table of people would run to tens of thousands of rows or values; the
# largest legitimate payload here is the explorer at a few hundred cells.
MAX_NUMERIC_ARRAY = 50
MAX_RECORDS = 1000
_ID_KEYS = {"seqn", "respondent_id", "respondent", "person_id", "participant_id"}
_ABS_PATH = re.compile(r"(^|[\s\"'(])(/(Users|home|private|tmp|var|opt|root|mnt)/|[A-Za-z]:\\)")


def output_path(route: str) -> Path:
    """`/api/dataset/by_sex` -> `public/data/api/dataset/by_sex.json`.

    The frontend derives the same name from the same route (api.ts), so the
    mapping is a rule, not a table that could fall out of step.
    """
    return OUT_DIR / f"{route.lstrip('/')}.json"


def serialise(payload: object) -> bytes:
    # Indented so a re-export reviews as a diff; brotli on the host takes most
    # of the cost back. allow_nan=False because JSON.parse would reject NaN.
    return (json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


# ------------------------------------------------------------------ audit


def _walk(node: object, where: str) -> Iterator[tuple[str, object]]:
    yield where, node
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _walk(value, f"{where}.{key}")
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value, f"{where}[]")


def audit(route: str, payload: object) -> list[str]:
    """Reasons this payload is not aggregate-only. Empty means it may ship."""
    problems: list[str] = []
    for where, node in _walk(payload, route):
        if isinstance(node, dict):
            ids = _ID_KEYS & {str(k).lower() for k in node}
            if ids:
                problems.append(f"{where}: respondent identifier {sorted(ids)}")
            n = node.get("n")
            if isinstance(n, int | float) and not isinstance(n, bool) and n < MIN_RELIABLE_N:
                # A small cell may say it exists (n) but nothing derived from
                # the people in it.
                if node.get("suppressed") is not True:
                    problems.append(f"{where}: n={n} below {MIN_RELIABLE_N} and not suppressed")
                leaked = [
                    k for k in ("estimate", "weighted_n", "ci_low", "ci_high", "se")
                    if node.get(k) is not None
                ]
                if leaked:
                    problems.append(f"{where}: n={n} cell carries {leaked}")
        elif isinstance(node, list):
            numeric = [v for v in node if isinstance(v, int | float) and not isinstance(v, bool)]
            if len(numeric) > MAX_NUMERIC_ARRAY:
                problems.append(f"{where}: {len(numeric)}-value array (per-person vector?)")
            if len(node) > MAX_RECORDS:
                problems.append(f"{where}: {len(node)} records (per-person table?)")
        elif isinstance(node, str) and _ABS_PATH.search(node):
            problems.append(f"{where}: filesystem path {node[:60]!r}")
    return problems


# ------------------------------------------------------------ fingerprint


def _module_file(name: str) -> Path | None:
    parts = name.split(".")
    if parts[0] not in {"app", "src"}:
        return None
    base = REPO_ROOT.joinpath(*parts)
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def source_files() -> list[Path]:
    """The in-repo import closure of the API, plus this module and the configs.

    Found by reading import statements rather than importing, so the answer is
    the same in CI, in a test run that already imported half of src/, and on
    the machine that has the data. It is deliberately broad: main.py also
    imports the predict path, so an edit there marks the export stale even
    though no GET response changes. Re-exporting is cheap; a stale page is not.
    """
    seen: set[Path] = set()
    stack = [_ENTRY, Path(__file__).resolve()]
    while stack:
        path = stack.pop()
        if path in seen:
            continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                # `from app.backend import content` names a module in the alias.
                names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            for name in names:
                found = _module_file(name)
                if found is not None:
                    stack.append(found)
                # Importing a.b.c runs a/__init__ and a/b/__init__ too.
                parts = name.split(".")
                for i in range(1, len(parts)):
                    parent = _module_file(".".join(parts[:i]))
                    if parent is not None:
                        stack.append(parent)
    files = seen | {REPO_ROOT / c for c in _CONFIGS}
    return sorted(files, key=lambda p: p.relative_to(REPO_ROOT).as_posix())


def code_fingerprint() -> str:
    digest = hashlib.sha256()
    for path in source_files():
        digest.update(path.relative_to(REPO_ROOT).as_posix().encode() + b"\0")
        # Normalise line endings so a Windows checkout agrees with Linux CI.
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------- commands


def export() -> dict:
    from fastapi.testclient import TestClient

    from app.backend.main import app

    written: dict[str, dict] = {}
    failures: list[str] = []
    with TestClient(app) as client, warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pandas FutureWarnings from the EDA helpers
        bodies: dict[str, bytes] = {}
        for route in ROUTES:
            response = client.get(route)
            if response.status_code != 200:
                failures.append(f"{route}: HTTP {response.status_code} {response.text[:200]}")
                continue
            payload = response.json()
            failures += audit(route, payload)
            bodies[route] = serialise(payload)
    if failures:
        # Nothing is written unless everything passes: a half-refreshed export
        # would mix two runs' numbers on one page.
        raise SystemExit("static export refused:\n  " + "\n  ".join(failures))

    for route, body in bodies.items():
        path = output_path(route)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
        written[route] = {
            "file": path.relative_to(OUT_DIR).as_posix(),
            "bytes": len(body),
            "sha256": _sha256(body),
        }
    manifest = {
        "note": (
            "Written by `python -m app.backend.static_export` from the live API "
            "routes. Do not edit by hand; `--check` compares these hashes."
        ),
        "code_fingerprint": code_fingerprint(),
        "routes": written,
    }
    MANIFEST.write_bytes(serialise(manifest))
    total = sum(r["bytes"] for r in written.values())
    print(f"wrote {len(written)} responses, {total:,} bytes, to {OUT_DIR.relative_to(REPO_ROOT)}")
    return manifest


def check() -> list[str]:
    """Reasons the committed export is stale or untrustworthy. Needs no data."""
    if not MANIFEST.is_file():
        return [f"{MANIFEST.relative_to(REPO_ROOT)} is missing — run `make static-data`"]
    manifest = json.loads(MANIFEST.read_text())
    problems: list[str] = []
    if manifest.get("code_fingerprint") != code_fingerprint():
        problems.append(
            "the API code or configs changed since the export "
            "(fingerprint mismatch) — rerun `make static-data`"
        )
    recorded = manifest.get("routes", {})
    if set(recorded) != set(ROUTES):
        problems.append(
            f"exported routes {sorted(recorded)} differ from ROUTES {sorted(ROUTES)}"
        )
    for route in ROUTES:
        entry = recorded.get(route)
        path = output_path(route)
        if entry is None:
            continue
        if not path.is_file():
            problems.append(f"{route}: {path.relative_to(REPO_ROOT)} is missing")
            continue
        body = path.read_bytes()
        if _sha256(body) != entry.get("sha256"):
            problems.append(f"{route}: {path.name} does not match the manifest (edited by hand?)")
        problems += audit(route, json.loads(body))
    expected = {output_path(r) for r in ROUTES} | {MANIFEST}
    strays = sorted(p for p in OUT_DIR.rglob("*.json") if p not in expected)
    problems += [f"stray file not produced by the export: {p.relative_to(REPO_ROOT)}" for p in strays]
    return problems


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true", help="verify the committed export without the data"
    )
    args = parser.parse_args(argv)
    if args.check:
        problems = check()
        if problems:
            print("static export is stale:\n  " + "\n  ".join(problems), file=sys.stderr)
            raise SystemExit(1)
        print(f"static export is current ({len(ROUTES)} routes)")
        return
    export()


if __name__ == "__main__":
    main()
