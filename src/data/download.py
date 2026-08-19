"""Download NHANES public-release .XPT files.

Fetches the files described in configs/pipeline.yaml for every selected cycle,
stores them unmodified under data/raw/<cycle>/ and records provenance (URL,
download date, sha256) in data/raw/manifest.json.

Verified endpoint: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/<year>/DataFiles/<file>.XPT
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import requests

from src.data.files import manifest_path
from src.utils.config import ProjectConfig, get_config
from src.utils.logging import get_logger
from src.utils.paths import external_dir, raw_dir

log = get_logger(__name__)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {}


def _save_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True))


def download_file(
    url: str,
    dest: Path,
    timeout: int = 120,
    retries: int = 3,
    skip_existing: bool = True,
) -> bool:
    """Download a file with retries. Returns True if file is present afterwards."""
    if skip_existing and dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=65536):
                        fh.write(chunk)
                tmp.replace(dest)
                return True
        except Exception as err:  # noqa: BLE001
            last_err = err
            log.warning("Attempt %s/%s failed for %s: %s", attempt, retries, url, err)
            time.sleep(min(2 ** attempt, 30))
    raise ConnectionError(f"Failed to download {url}: {last_err}") from last_err


def download_reference_files(
    cfg: ProjectConfig, manifest: dict, skip_existing: bool = True
) -> dict:
    """Fetch cross-cycle reference files into data/external/.

    These are published once for all cycles rather than per cycle — the Multum
    drug classification covers 1988-2020 in a single file — so they do not fit
    the per-cycle loop. Without them the pipeline still runs but silently loses
    a derived variable, which is why they are downloaded here rather than left
    as a manual step.
    """
    target = external_dir()
    for name, spec in cfg.reference_files.items():
        stem = spec["file"]
        file_name = f"{stem}.XPT"
        dest = target / file_name
        key = f"external/{file_name}"
        if skip_existing and manifest.get(key, {}).get("sha256") and dest.exists():
            continue
        url = cfg.base_url.format(year=spec["year"], file=stem)
        log.info("Downloading reference file %s -> %s", url, dest)
        if not download_file(url, dest, skip_existing=skip_existing):
            log.warning("Reference file %s could not be downloaded", file_name)
            continue
        manifest[key] = {
            "reference": name,
            "file": file_name,
            "url": url,
            "path": str(dest),
            "size_bytes": dest.stat().st_size,
            "sha256": _sha256(dest),
            "description": spec.get("description", ""),
            "download_date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    return manifest


def download_all(cfg: ProjectConfig, skip_existing: bool = True) -> dict:
    manifest = _load_manifest(manifest_path())
    base = raw_dir()
    for cycle in cfg.cycles:
        for component, stem in cfg.components.items():
            if not cfg.component_available(component, cycle.label):
                log.info("Skipping %s for %s (not released)", stem, cycle.label)
                continue
            file_stem = cycle.file_name(stem)
            file_name = f"{file_stem}.XPT"
            dest = base / cycle.label / file_name
            key = f"{cycle.label}/{file_name}"
            if skip_existing and manifest.get(key, {}).get("sha256") and dest.exists():
                continue
            url = cfg.base_url.format(year=cycle.year, file=file_stem)
            log.info("Downloading %s -> %s", url, dest)
            download_file(url, dest, skip_existing=skip_existing)
            manifest[key] = {
                "cycle": cycle.label,
                "component": component,
                "file": file_name,
                "url": url,
                "path": str(dest.relative_to(base.parent)),
                "size_bytes": dest.stat().st_size,
                "sha256": _sha256(dest),
                "download_date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
    manifest = download_reference_files(cfg, manifest, skip_existing=skip_existing)
    _save_manifest(manifest_path(), manifest)
    return manifest


def verify_manifest(cfg: ProjectConfig) -> list[str]:
    """Check every expected file exists and matches its recorded sha256.

    Returns a list of problems (empty if all good).
    """
    manifest = _load_manifest(manifest_path())
    problems: list[str] = []
    for cycle in cfg.cycles:
        for stem in cfg.components.values():
            if not cfg.component_available(cycle_of_stem(cfg, stem), cycle.label):
                continue
            file_name = f"{cycle.file_name(stem)}.XPT"
            dest = raw_dir() / cycle.label / file_name
            key = f"{cycle.label}/{file_name}"
            if not dest.exists():
                problems.append(f"missing file: {dest}")
                continue
            entry = manifest.get(key)
            if entry and entry.get("sha256"):
                actual = _sha256(dest)
                if actual != entry["sha256"]:
                    problems.append(f"hash mismatch: {dest}")
            else:
                problems.append(f"no manifest entry: {key}")
    return problems


def cycle_of_stem(cfg: ProjectConfig, stem: str) -> str:
    """Return the component name for a file stem (for availability checks)."""
    for name, s in cfg.components.items():
        if s == stem:
            return name
    return stem


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download NHANES public data files.")
    parser.add_argument("--check", action="store_true", help="Verify integrity without downloading.")
    parser.add_argument(
        "--force", action="store_true", help="Re-download files even if already present."
    )
    args = parser.parse_args(argv)
    cfg = get_config()
    if args.check:
        problems = verify_manifest(cfg)
        if problems:
            for p in problems:
                log.error(p)
            raise SystemExit(1)
        log.info("All %s raw files present and verified.", len(_load_manifest(manifest_path())))
        return
    download_all(cfg, skip_existing=not args.force)
    problems = verify_manifest(cfg)
    if problems:
        for p in problems:
            log.error(p)
        raise SystemExit(1)
    log.info("Download complete. All files verified.")


if __name__ == "__main__":
    main()
