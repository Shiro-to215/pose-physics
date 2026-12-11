from __future__ import annotations

from typing import Any

import numpy as np

from src.metrics.registry import BaseMetric, register_metric
from src.metrics.virtual_points import PointStore
from src.models.config import MetricSpec
from src.models.trial import MetricResult, MetricSeries, PoseTrial


def _compute_angle_series(
    store: PointStore,
    a: str,
    b: str,
    c: str,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    pa, va, ia = store.get(a)
    pb, vb, ib = store.get(b)
    v1 = pa - pb

    t_len = pa.shape[0]
    if PointStore.is_reference_axis(c):
        ref = np.array([1.0, 0.0] if c == "horizontal" else [0.0, 1.0], dtype=np.float64)
        v2 = np.broadcast_to(ref, (t_len, 2)).copy()
        vc = np.ones(t_len, dtype=bool)
        ic = np.zeros(t_len, dtype=bool)
    else:
        pc, vc, ic = store.get(c)
        v2 = pc - pb

    n1 = np.linalg.norm(v1, axis=-1)
    n2 = np.linalg.norm(v2, axis=-1)
    valid = va & vb & vc & (n1 > 1e-8) & (n2 > 1e-8)

    out = np.full(t_len, np.nan, dtype=np.float64)
    if np.any(valid):
        u1 = v1[valid]
        u2 = v2[valid]
        dot = u1[:, 0] * u2[:, 0] + u1[:, 1] * u2[:, 1]
        cross = u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0]
        if mode == "signed":
            out[valid] = np.degrees(np.arctan2(cross, dot))
        else:
            cos_theta = np.clip(dot / (n1[valid] * n2[valid]), -1.0, 1.0)
            interior = np.degrees(np.arccos(cos_theta))
            out[valid] = (180.0 - interior) if mode == "flexion" else interior

    interp = valid & (ia | ib | ic)
    return out, interp


def _summarize_series(values: np.ndarray, time_sec: np.ndarray, active_slice: slice) -> dict[str, Any]:
    sl = active_slice if active_slice.stop > active_slice.start else slice(0, len(values))
    v = values[sl]
    t = time_sec[sl]
    fin = np.isfinite(v)
    if not np.any(fin):
        return {"min": None, "max": None, "mean": None, "min_time_sec": None, "max_time_sec": None}
    vf = v[fin]
    tf = t[fin]
    return {
        "min": float(np.min(vf)),
        "max": float(np.max(vf)),
        "mean": float(np.mean(vf)),
        "min_time_sec": float(tf[int(np.argmin(vf))]),
        "max_time_sec": float(tf[int(np.argmax(vf))]),
    }


@register_metric
class ThreePointAngleMetric(BaseMetric):
    """Compute 3-point angle (a - b - c) or 2-point segment angle relative to an axis."""

    metric_type = "three_point_angle"
    display_name_ja = "3点角度 / セグメント角"

    def compute(
        self,
        trial: PoseTrial,
        points_smooth: PointStore,
        points_raw: PointStore,
        comparison_stores: dict[str, PointStore],
        spec: MetricSpec,
        upstream: dict[str, MetricResult],
    ) -> MetricResult:
        a = str(spec.params["a"])
        b = str(spec.params["b"])
        c = str(spec.params["c"])
        mode = str(spec.params.get("mode", "interior"))
        if mode not in ("interior", "flexion", "signed"):
            raise ValueError(f"Invalid angle mode '{mode}' for metric '{spec.id}'")

        smooth_vals, interp_mask = _compute_angle_series(points_smooth, a, b, c, mode)
        raw_vals, _ = _compute_angle_series(points_raw, a, b, c, mode)
        comp_vals = {
            cname: _compute_angle_series(cstore, a, b, c, mode)[0]
            for cname, cstore in comparison_stores.items()
        }

        summary = _summarize_series(smooth_vals, trial.time_axis_sec, trial.active_slice)
        series = MetricSeries(
            key="angle_deg",
            label=spec.label,
            unit="deg",
            values=smooth_vals,
            raw_values=raw_vals,
            interpolated_mask=interp_mask,
            comparison_values=comp_vals,
        )
        return MetricResult(
            spec_id=spec.id,
            metric_type=self.metric_type,
            label=spec.label,
            series=[series],
            summary=summary,
            overlay_meta={"kind": "angle", "a": a, "b": b, "c": c, "mode": mode},
        )
