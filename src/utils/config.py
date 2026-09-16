"""Central configuration loader.

Loads configs/pipeline.yaml (cycles, components, endpoints) and
configs/variables.yaml (variable codebook) into typed, queryable objects.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

from src.utils.paths import REPO_ROOT

load_dotenv()

CONFIG_DIR = REPO_ROOT / "configs"


def config_path() -> Path:
    """Path to the pipeline config, for cache invalidation by consumers."""
    return CONFIG_DIR / "pipeline.yaml"


def variables_path() -> Path:
    return CONFIG_DIR / "variables.yaml"


@dataclass(frozen=True)
class Cycle:
    label: str
    year: int
    suffix: str
    duration: float = 2.0
    file_prefix: str | None = None

    def file_name(self, stem: str) -> str:
        """Raw file stem for a component in this cycle.

        Standard cycles use <STEM>_<suffix> (e.g. DEMO_E); the 2017-March 2020
        pre-pandemic file uses a P_ prefix with no cycle suffix (e.g. P_DEMO).
        """
        if self.file_prefix:
            return f"{self.file_prefix}{stem}"
        return f"{stem}_{self.suffix}"


@dataclass(frozen=True)
class VariableSpec:
    clean: str
    domain: str
    type: str
    source: str | None
    description: str
    component: str | None = None
    value_map: dict[int | str, object] = field(default_factory=dict)
    by_cycle: dict[str, str] = field(default_factory=dict)
    by_cycle_component: dict[str, str] = field(default_factory=dict)
    special_codes: dict[int | str, object] = field(default_factory=dict)
    missing_codes: list = field(default_factory=list)
    aggregate: str | None = None
    derive: str | None = None
    cycles: tuple[str, ...] | None = None


@dataclass
class ProjectConfig:
    cycles: list[Cycle]
    components: dict[str, str]
    component_cycles: dict[str, tuple[str, ...]]
    base_url: str
    variables: dict[str, VariableSpec]
    phq_items: list[str]
    pooled_weight_basis: str
    survey_design: dict[str, str]
    dataset_only_cycles: tuple[str, ...] = ()
    # Cross-cycle reference files (e.g. the Multum drug classification), which
    # are published once rather than per cycle and land in data/external/.
    reference_files: dict[str, dict] = field(default_factory=dict)
    seed: int = 42

    def cycle_labels(self) -> list[str]:
        return [c.label for c in self.cycles]

    def analytic_cycles(self) -> list[Cycle]:
        """Cycles included in analytical work (EDA, stats, ML)."""
        return [c for c in self.cycles if c.label not in self.dataset_only_cycles]

    def analytic_cycle_labels(self) -> list[str]:
        return [c.label for c in self.analytic_cycles()]

    def is_analytic(self, cycle_label: str) -> bool:
        return cycle_label not in self.dataset_only_cycles

    @property
    def pooled_total_years(self) -> float:
        return sum(c.duration for c in self.analytic_cycles())

    def weight_factor(self, cycle_label: str) -> float:
        """Time-share multiplier applied to a cycle's raw survey weight.

        The denominator is the analytic (non-dataset-only) total years, so
        dataset-only cycles carry weights on the same scale as the analytic
        cycles without disturbing existing pooled weights.
        """
        for c in self.cycles:
            if c.label == cycle_label:
                return c.duration / self.pooled_total_years
        raise KeyError(f"Unknown cycle: {cycle_label}")

    def component_available(self, component: str, cycle_label: str) -> bool:
        allowed = self.component_cycles.get(component)
        return allowed is None or cycle_label in allowed

    def source_for(self, clean: str, cycle_label: str) -> str | None:
        """Resolve the raw column for a clean variable in a given cycle."""
        spec = self.variables[clean]
        return spec.by_cycle.get(cycle_label, spec.source)

    def file_for(self, component: str, cycle: Cycle) -> str:
        stem = self.components[component]
        return cycle.file_name(stem)

    def variable_specs(self, domain: str | None = None) -> list[VariableSpec]:
        return [v for v in self.variables.values() if domain is None or v.domain == domain]


def load_config(path: Path | None = None, variables_file: Path | None = None) -> ProjectConfig:
    pipeline_path = path or config_path()
    variables_file = variables_file or variables_path()

    with pipeline_path.open() as fh:
        pipeline = yaml.safe_load(fh)
    with variables_file.open() as fh:
        variables_yaml = yaml.safe_load(fh)

    cycles = [Cycle(**c) for c in pipeline["cycles"]]
    variables = {}
    for item in variables_yaml["variables"]:
        clean = item.pop("clean")
        variables[clean] = VariableSpec(
            clean=clean,
            domain=item.pop("domain"),
            type=item.pop("type"),
            source=item.pop("source", None),
            description=item.pop("description", ""),
            component=item.pop("component", None),
            value_map=item.pop("value_map", {}) or {},
            by_cycle=item.pop("by_cycle", {}) or {},
            by_cycle_component=item.pop("by_cycle_component", {}) or {},
            special_codes=item.pop("special_codes", {}) or {},
            missing_codes=list(item.pop("missing_codes", []) or []),
            aggregate=item.pop("aggregate", None),
            derive=item.pop("derive", None),
            cycles=_parse_cycles(item.pop("cycles", None)),
        )

    cfg = ProjectConfig(
        cycles=cycles,
        components=pipeline["components"],
        component_cycles={
            k: _parse_cycles(v) for k, v in pipeline.get("component_cycles", {}).items()
        },
        base_url=pipeline["base_url"],
        variables=variables,
        phq_items=variables_yaml["phq_items"],
        pooled_weight_basis=pipeline.get("pooled_weight_basis", ""),
        survey_design=pipeline["survey_design"],
        dataset_only_cycles=_parse_cycles(pipeline.get("dataset_only_cycles", [])) or (),
        reference_files=pipeline.get("reference_files", {}) or {},
        seed=int(seed_from_env()),
    )
    return cfg


def _parse_cycles(raw: object) -> tuple[str, ...] | None:
    """None means 'available in all cycles'; a tuple restricts availability."""
    if not raw:
        return None
    return tuple(raw)


def seed_from_env() -> int:
    import os

    return int(os.getenv("RANDOM_SEED", "42"))


def set_random_seed(seed: int | None = None) -> int:
    """Seed python and numpy globally. Returns the seed used.

    sklearn has no global seed to set: its estimators draw from numpy's global
    RandomState unless given an explicit ``random_state``, which seeding numpy
    above already covers. This used to call ``check_random_state(seed)`` and
    discard the result — that constructs a RandomState and sets nothing, so it
    read as sklearn being handled when it was not.
    """
    import numpy as np

    seed = seed or seed_from_env()
    random.seed(seed)
    np.random.seed(seed)
    return seed


_default_config: ProjectConfig | None = None
_default_mtime: int | None = None


def get_config() -> ProjectConfig:
    """Return the pipeline config, reloading if the config files changed.

    The backend caches derived tables on the config file's mtime (see
    ``app.backend.explorer_data._cache_key``), which is only sound if an edit to
    the config actually reaches this loader. Track the next expected mtime and
    reload when it moves, so a config edit is picked up without a restart.
    """
    global _default_config, _default_mtime
    path = config_path()
    mtime = int(path.stat().st_mtime_ns) if path.exists() else None
    if _default_config is None or mtime != _default_mtime:
        _default_config = load_config(path, variables_path())
        _default_mtime = mtime
    return _default_config


def reset_config() -> None:
    """Drop the cached config so the next call reloads from disk.

    Tests that point ``config_path`` at a temp file need this before the mtime
    guard can observe a config change.
    """
    global _default_config, _default_mtime
    _default_config = None
    _default_mtime = None
