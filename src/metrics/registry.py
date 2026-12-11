from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np

from src.metrics.virtual_points import PointStore
from src.models.config import MetricSpec
from src.models.trial import MetricResult, PoseTrial


class BaseMetric(ABC):
    """Base interface for all pluggable physical quantity modules."""

    metric_type: ClassVar[str]
    display_name_ja: ClassVar[str]
    depends_on: ClassVar[tuple[str, ...]] = ()

    @abstractmethod
    def compute(
        self,
        trial: PoseTrial,
        points_smooth: PointStore,
        points_raw: PointStore,
        comparison_stores: dict[str, PointStore],
        spec: MetricSpec,
        upstream: dict[str, MetricResult],
    ) -> MetricResult:
        """Compute one metric and return its MetricResult."""


_REGISTRY: dict[str, type[BaseMetric]] = {}


def register_metric(cls: type[BaseMetric]) -> type[BaseMetric]:
    """Class decorator registering a metric plugin by its metric_type."""
    mtype = getattr(cls, "metric_type", "")
    if not mtype:
        raise ValueError(f"Metric class {cls.__name__} must define a non-empty metric_type")
    _REGISTRY[mtype] = cls
    return cls


def _ensure_builtin_metrics_loaded() -> None:
    import src.metrics.angle  # noqa: F401
    import src.metrics.kinematics  # noqa: F401


def list_registered_metrics() -> list[dict[str, Any]]:
    _ensure_builtin_metrics_loaded()
    return [
        {
            "metric_type": mtype,
            "display_name_ja": cls.display_name_ja,
            "depends_on": list(cls.depends_on),
        }
        for mtype, cls in _REGISTRY.items()
    ]


def _topological_sort_specs(specs: list[MetricSpec]) -> list[MetricSpec]:
    """Order enabled MetricSpecs respecting plugin depends_on while preserving user order."""
    enabled = [s for s in specs if s.enabled]
    remaining = list(enabled)
    ordered: list[MetricSpec] = []
    done_types: set[str] = set()

    while remaining:
        progressed = False
        next_remaining: list[MetricSpec] = []
        for spec in remaining:
            cls = _REGISTRY.get(spec.metric_type)
            if cls is None:
                raise KeyError(
                    f"Unknown metric_type '{spec.metric_type}'. Registered: {sorted(_REGISTRY)}"
                )
            deps = set(cls.depends_on)
            # Only block on dependencies that exist among enabled specs
            active_types = {s.metric_type for s in remaining} | done_types
            unmet = (deps & active_types) - done_types
            if not unmet:
                ordered.append(spec)
                done_types.add(spec.metric_type)
                progressed = True
            else:
                next_remaining.append(spec)
        if not progressed:
            # Break potential cycle or missing optional dependency gracefully
            ordered.extend(next_remaining)
            break
        remaining = next_remaining
    return ordered


def execute_metrics(
    trial: PoseTrial,
    specs: list[MetricSpec],
    comparison_trajectories: dict[str, np.ndarray] | None = None,
) -> dict[str, MetricResult]:
    """Execute all enabled metrics in dependency order."""
    _ensure_builtin_metrics_loaded()

    points_smooth = PointStore(trial.smooth_xy_m, trial.valid_mask, trial.interpolated_mask)
    points_raw = PointStore(trial.norm_xy_m, trial.valid_mask, trial.interpolated_mask)
    comp_stores = {
        label: PointStore(xy, trial.valid_mask, trial.interpolated_mask)
        for label, xy in (comparison_trajectories or {}).items()
    }

    ordered_specs = _topological_sort_specs(specs)
    results: dict[str, MetricResult] = {}
    for spec in ordered_specs:
        cls = _REGISTRY[spec.metric_type]
        instance = cls()
        res = instance.compute(
            trial=trial,
            points_smooth=points_smooth,
            points_raw=points_raw,
            comparison_stores=comp_stores,
            spec=spec,
            upstream=results,
        )
        results[spec.id] = res
    return results
