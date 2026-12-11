from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import savgol_filter

from src.core.smoothing import _contiguous_true_runs, _odd_window_frames
from src.metrics.registry import BaseMetric, register_metric
from src.metrics.virtual_points import PointStore
from src.models.config import MetricSpec
from src.models.trial import MetricResult, MetricSeries, PoseTrial

COMPONENT_META: dict[str, tuple[str, str]] = {
    "vx": ("水平速度 Vx", "m/s"),
    "vy": ("鉛直速度 Vy", "m/s"),
    "speed": ("合成速さ |V|", "m/s"),
    "angle_deg": ("速度方向角", "deg"),
}


def _differentiate_2d(
    xy: np.ndarray,
    valid: np.ndarray,
    ts: np.ndarray,
    fps: float,
    diff_method: str,
    window_ms: float = 45.0,
) -> tuple[np.ndarray, np.ndarray]:
    t_len = xy.shape[0]
    vx = np.full(t_len, np.nan, dtype=np.float64)
    vy = np.full(t_len, np.nan, dtype=np.float64)
    dt_med = float(np.median(np.diff(ts))) if len(ts) >= 2 else (1.0 / max(fps, 1.0))

    for start, end in _contiguous_true_runs(valid):
        n = end - start
        if n < 2:
            continue
        seg_xy = xy[start:end]
        seg_ts = ts[start:end]

        if diff_method == "savgol" and n >= 5:
            win = _odd_window_frames(window_ms, fps, min_len=5)
            if win > n:
                win = n if n % 2 == 1 else n - 1
            if win >= 5:
                vx[start:end] = savgol_filter(
                    seg_xy[:, 0], window_length=win, polyorder=3, deriv=1, delta=dt_med, mode="interp"
                )
                vy[start:end] = savgol_filter(
                    seg_xy[:, 1], window_length=win, polyorder=3, deriv=1, delta=dt_med, mode="interp"
                )
                continue

        vx[start:end] = np.gradient(seg_xy[:, 0], seg_ts)
        vy[start:end] = np.gradient(seg_xy[:, 1], seg_ts)

    return vx, vy


def _compute_velocity_components(
    store: PointStore,
    point: str,
    ts: np.ndarray,
    fps: float,
    diff_method: str,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    xy, valid, interp = store.get(point)
    vx, vy = _differentiate_2d(xy, valid, ts, fps, diff_method)
    speed = np.hypot(vx, vy)
    angle_deg = np.degrees(np.arctan2(vy, vx))
    return {"vx": vx, "vy": vy, "speed": speed, "angle_deg": angle_deg}, interp


def _summarize(values: np.ndarray, time_sec: np.ndarray, active_slice: slice) -> dict[str, Any]:
    sl = active_slice if active_slice.stop > active_slice.start else slice(0, len(values))
    v = values[sl]
    t = time_sec[sl]
    fin = np.isfinite(v)
    if not np.any(fin):
        return {"min": None, "max": None, "mean": None, "max_time_sec": None}
    vf = v[fin]
    tf = t[fin]
    return {
        "min": float(np.min(vf)),
        "max": float(np.max(vf)),
        "mean": float(np.mean(vf)),
        "max_time_sec": float(tf[int(np.argmax(vf))]),
    }


@register_metric
class PointVelocityMetric(BaseMetric):
    """Compute velocity components (Vx, Vy, |V|, direction angle) for any point."""

    metric_type = "point_velocity"
    display_name_ja = "任意点の速度 (Vx / Vy / |V|)"

    def compute(
        self,
        trial: PoseTrial,
        points_smooth: PointStore,
        points_raw: PointStore,
        comparison_stores: dict[str, PointStore],
        spec: MetricSpec,
        upstream: dict[str, MetricResult],
    ) -> MetricResult:
        point = str(spec.params["point"])
        components = list(spec.params.get("components", ["vx", "vy", "speed"]))
        diff_method = str(spec.params.get("diff_method", "central"))

        smooth_map, interp_mask = _compute_velocity_components(
            points_smooth, point, trial.timestamps_sec, trial.fps, diff_method
        )
        raw_map, _ = _compute_velocity_components(
            points_raw, point, trial.timestamps_sec, trial.fps, "central"
        )
        comp_maps = {
            cname: _compute_velocity_components(
                cstore, point, trial.timestamps_sec, trial.fps, diff_method
            )[0]
            for cname, cstore in comparison_stores.items()
        }

        series_list: list[MetricSeries] = []
        summary: dict[str, Any] = {}
        for comp in components:
            if comp not in COMPONENT_META:
                raise ValueError(f"Unsupported velocity component '{comp}' in '{spec.id}'")
            comp_label, unit = COMPONENT_META[comp]
            vals = smooth_map[comp]
            series_list.append(
                MetricSeries(
                    key=comp,
                    label=f"{spec.label} - {comp_label}",
                    unit=unit,
                    values=vals,
                    raw_values=raw_map[comp],
                    interpolated_mask=interp_mask,
                    comparison_values={cname: cmap[comp] for cname, cmap in comp_maps.items()},
                )
            )
            summary[comp] = _summarize(vals, trial.time_axis_sec, trial.active_slice)

        return MetricResult(
            spec_id=spec.id,
            metric_type=self.metric_type,
            label=spec.label,
            series=series_list,
            summary=summary,
            overlay_meta={"kind": "velocity", "point": point},
        )
