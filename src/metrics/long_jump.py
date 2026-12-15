from __future__ import annotations

from typing import Any, Literal

import numpy as np
from scipy.signal import find_peaks

from src.metrics.angle import _compute_angle_series
from src.metrics.kinematics import _differentiate_2d
from src.metrics.virtual_points import PointStore
from src.models.config import CameraRole, LongJumpEvent, StepContact, TrialAnnotations
from src.models.trial import MetricResult, PoseTrial


def infer_camera_role(camera_id: str, pose_dir: str) -> CameraRole:
    """Infer Long Jump camera role from folder/camera names."""
    text = f"{camera_id} {pose_dir}".lower()
    if "助走" in text or "approach" in text:
        return "approach"
    if "空中" in text or "着地" in text or "flight" in text or "landing" in text:
        return "flight"
    if "踏切" in text or "takeoff" in text:
        return "takeoff"
    return "takeoff"


def _active_bounds(trial: PoseTrial) -> tuple[int, int]:
    t_len = int(trial.raw_xy_px.shape[0])
    a0, a1 = trial.active_slice.start, trial.active_slice.stop
    if a1 > a0:
        return a0, a1
    return 0, t_len


def _interp_nan(arr: np.ndarray) -> np.ndarray:
    out = arr.astype(np.float64, copy=True)
    fin = np.isfinite(out)
    if np.all(fin) or not np.any(fin):
        return out
    idx = np.arange(len(out))
    return np.interp(idx, idx[fin], out[fin])


def _detect_steps_ankle_y_min(
    la_xy: np.ndarray,
    la_valid: np.ndarray,
    ra_xy: np.ndarray,
    ra_valid: np.ndarray,
    a0: int,
    a1: int,
    fps: float,
) -> list[StepContact]:
    """Detect ground-contact steps from alternating left/right ankle Y local minima."""
    min_leg_dist = max(3, int(round(0.24 * fps)))
    min_step_dist = max(2, int(round(0.14 * fps)))
    candidates: list[tuple[int, Literal["L", "R"], float]] = []

    for foot, xy, val in (("L", la_xy, la_valid), ("R", ra_xy, ra_valid)):
        sl_val = val[a0:a1] & np.isfinite(xy[a0:a1, 1])
        if np.sum(sl_val) < 5:
            continue
        y_seg = _interp_nan(np.where(sl_val, xy[a0:a1, 1], np.nan))
        g_thresh = float(np.percentile(y_seg, 35)) + 0.14
        peaks, _ = find_peaks(-y_seg, distance=min_leg_dist, prominence=0.015)
        for p in peaks:
            if y_seg[p] <= g_thresh and sl_val[p]:
                candidates.append((a0 + int(p), foot, float(y_seg[p])))

    candidates.sort(key=lambda x: x[0])
    filtered: list[tuple[int, Literal["L", "R"], float]] = []
    for f, foot, yv in candidates:
        if not filtered:
            filtered.append((f, foot, yv))
            continue
        pf, pfoot, pyv = filtered[-1]
        if f - pf < min_step_dist:
            if yv < pyv:
                filtered[-1] = (f, foot, yv)
        elif foot == pfoot and f - pf < min_leg_dist:
            if yv < pyv:
                filtered[-1] = (f, foot, yv)
        else:
            filtered.append((f, foot, yv))

    return [StepContact(frame=f, foot=foot) for f, foot, _ in filtered]


def _detect_steps_zeni(
    la_xy: np.ndarray,
    la_valid: np.ndarray,
    ra_xy: np.ndarray,
    ra_valid: np.ndarray,
    mh_xy: np.ndarray,
    mh_valid: np.ndarray,
    a0: int,
    a1: int,
    fps: float,
) -> list[StepContact]:
    """Detect foot-strike events via Zeni et al. (2008): maxima of (ankle_x - mid_hip_x)."""
    min_leg_dist = max(3, int(round(0.24 * fps)))
    min_step_dist = max(2, int(round(0.14 * fps)))
    candidates: list[tuple[int, Literal["L", "R"], float]] = []

    for foot, xy, val in (("L", la_xy, la_valid), ("R", ra_xy, ra_valid)):
        sl_val = val[a0:a1] & mh_valid[a0:a1] & np.isfinite(xy[a0:a1, 0]) & np.isfinite(mh_xy[a0:a1, 0])
        if np.sum(sl_val) < 5:
            continue
        rel_x = _interp_nan(np.where(sl_val, xy[a0:a1, 0] - mh_xy[a0:a1, 0], np.nan))
        peaks, _ = find_peaks(rel_x, distance=min_leg_dist, prominence=0.06)
        for p in peaks:
            if sl_val[p]:
                candidates.append((a0 + int(p), foot, float(rel_x[p])))

    candidates.sort(key=lambda x: x[0])
    filtered: list[tuple[int, Literal["L", "R"], float]] = []
    for f, foot, rv in candidates:
        if not filtered:
            filtered.append((f, foot, rv))
            continue
        pf, pfoot, prv = filtered[-1]
        if f - pf < min_step_dist:
            if rv > prv:
                filtered[-1] = (f, foot, rv)
        elif foot == pfoot and f - pf < min_leg_dist:
            if rv > prv:
                filtered[-1] = (f, foot, rv)
        else:
            filtered.append((f, foot, rv))

    return [StepContact(frame=f, foot=foot) for f, foot, _ in filtered]


def detect_long_jump_annotations(
    trial: PoseTrial,
    role: CameraRole,
    step_method: Literal["ankle_y_min", "zeni"] = "ankle_y_min",
    diff_method: str = "central",
    window_ms: float = 45.0,
) -> TrialAnnotations:
    """Auto-detect Long Jump step contacts and key events for the specified camera role."""
    xy_m = trial.smooth_xy_m if trial.smooth_xy_m.size else trial.norm_xy_m
    store = PointStore(xy_m, trial.valid_mask, trial.interpolated_mask)
    mh_xy, mh_val, _ = store.get("mid_hip")
    la_xy, la_val, _ = store.get("left_ankle")
    ra_xy, ra_val, _ = store.get("right_ankle")
    _, mh_vy = _differentiate_2d(
        mh_xy, mh_val, trial.timestamps_sec, trial.fps, diff_method, window_ms=window_ms
    )

    a0, a1 = _active_bounds(trial)
    fps = max(1.0, float(trial.fps))
    if a1 - a0 < 6:
        return TrialAnnotations(camera_role=role)

    if role == "approach":
        if step_method == "zeni":
            steps = _detect_steps_zeni(la_xy, la_val, ra_xy, ra_val, mh_xy, mh_val, a0, a1, fps)
        else:
            steps = _detect_steps_ankle_y_min(la_xy, la_val, ra_xy, ra_val, a0, a1, fps)
        return TrialAnnotations(camera_role="approach", events=[], steps=steps)

    if role == "takeoff":
        vy_sl = mh_vy[a0:a1]
        vy_fin = np.where(np.isfinite(vy_sl), vy_sl, -np.inf)
        # Avoid edge-frame gradient artifacts when picking peak Vy
        pad = 2 if (a1 - a0) > 10 else 0
        peak_local = pad + int(np.argmax(vy_fin[pad : len(vy_fin) - pad]))
        peak_vy_idx = a0 + peak_local

        win_lo = max(a0, peak_vy_idx - int(round(0.20 * fps)))
        l_win = la_xy[win_lo : peak_vy_idx + 1, 1]
        r_win = ra_xy[win_lo : peak_vy_idx + 1, 1]
        l_med = float(np.nanmedian(l_win)) if np.any(np.isfinite(l_win)) else 99.0
        r_med = float(np.nanmedian(r_win)) if np.any(np.isfinite(r_win)) else 99.0
        to_xy = la_xy if l_med <= r_med else ra_xy
        to_y = _interp_nan(to_xy[:, 1])

        min_ground = float(np.nanmin(to_y[win_lo : peak_vy_idx + 1]))
        # TO: takeoff ankle lifts above ground_min + 0.055 m around peak_vy_idx
        search_hi = min(a1 - 1, peak_vy_idx + int(round(0.06 * fps)))
        to_frame = peak_vy_idx
        for f in range(max(a0, peak_vy_idx - int(round(0.08 * fps))), search_hi + 1):
            if np.isfinite(to_y[f]) and to_y[f] >= min_ground + 0.055 and mh_vy[f] > 0.5:
                to_frame = f
                break

        # TD: look back 40..280 ms before TO where takeoff ankle drops to ground level
        td_lo = max(a0, to_frame - int(round(0.28 * fps)))
        td_hi = max(a0 + 1, to_frame - int(round(0.04 * fps)))
        td_frame = td_lo + int(np.argmin(to_y[td_lo : td_hi + 1]))
        for f in range(td_lo, td_hi + 1):
            if np.isfinite(to_y[f]) and to_y[f] <= min_ground + 0.045:
                td_frame = f
                break

        # Detect preceding approach steps before TD for pre_1 / pre_2
        events: list[LongJumpEvent] = []
        if td_frame > a0 + int(round(0.15 * fps)):
            pre_steps = _detect_steps_ankle_y_min(
                la_xy, la_val, ra_xy, ra_val, a0, max(a0 + 6, td_frame - int(round(0.08 * fps))), fps
            )
            if len(pre_steps) >= 2:
                events.append(LongJumpEvent(key="pre_2", label="2歩前接地", frame=pre_steps[-2].frame))
            if len(pre_steps) >= 1:
                events.append(LongJumpEvent(key="pre_1", label="1歩前接地", frame=pre_steps[-1].frame))

        events.append(LongJumpEvent(key="td", label="踏切接地 (TD)", frame=td_frame))
        events.append(LongJumpEvent(key="to", label="踏切離地 (TO)", frame=to_frame))
        return TrialAnnotations(camera_role="takeoff", events=events, steps=[])

    # role == "flight"
    y_sl = mh_xy[a0:a1, 1]
    y_fin = np.where(np.isfinite(y_sl), y_sl, -np.inf)
    apex_frame = a0 + int(np.argmax(y_fin))
    to_frame = a0
    min_ank_y = np.fmin(
        np.where(la_val & np.isfinite(la_xy[:, 1]), la_xy[:, 1], np.inf),
        np.where(ra_val & np.isfinite(ra_xy[:, 1]), ra_xy[:, 1], np.inf),
    )
    if apex_frame > a0 + 3:
        # Look for takeoff lift-off near start if athlete is still near ground early
        early_end = min(apex_frame, a0 + int(round(0.20 * fps)))
        low_idx = np.flatnonzero(min_ank_y[a0:early_end] <= 0.18)
        if len(low_idx) > 0:
            to_frame = a0 + int(low_idx[-1])

    land_frame = a1 - 1
    if a1 - 1 > apex_frame + 2:
        post = min_ank_y[apex_frame:a1]
        post_fin = post[np.isfinite(post)]
        if len(post_fin) > 0:
            land_min = float(np.min(post_fin))
            hits = np.flatnonzero(np.isfinite(post) & (post <= land_min + 0.05))
            if len(hits) > 0:
                land_frame = apex_frame + int(hits[0])

    return TrialAnnotations(
        camera_role="flight",
        events=[
            LongJumpEvent(key="to", label="離地 (TO)", frame=to_frame),
            LongJumpEvent(key="apex", label="最高点 (Apex)", frame=apex_frame),
            LongJumpEvent(key="landing", label="着地 (Landing)", frame=land_frame),
        ],
        steps=[],
    )


def _safe_val(arr: np.ndarray, idx: int) -> float | None:
    if 0 <= idx < len(arr) and np.isfinite(arr[idx]):
        return float(arr[idx])
    return None


def compute_long_jump_analysis(
    trial: PoseTrial,
    metrics: dict[str, MetricResult],
    annotations: TrialAnnotations,
    diff_method: str = "central",
    window_ms: float = 45.0,
) -> dict[str, Any]:
    """Compute Long Jump role-specific KPIs, approach step speeds, and event snapshots."""
    xy_m = trial.smooth_xy_m if trial.smooth_xy_m.size else trial.norm_xy_m
    store = PointStore(xy_m, trial.valid_mask, trial.interpolated_mask)
    mh_xy, mh_val, _ = store.get("mid_hip")
    la_xy, _, _ = store.get("left_ankle")
    ra_xy, _, _ = store.get("right_ankle")
    mh_vx, mh_vy = _differentiate_2d(
        mh_xy, mh_val, trial.timestamps_sec, trial.fps, diff_method, window_ms=window_ms
    )

    l_knee, _ = _compute_angle_series(store, "left_hip", "left_knee", "left_ankle", "interior")
    r_knee, _ = _compute_angle_series(store, "right_hip", "right_knee", "right_ankle", "interior")
    trunk_lean, _ = _compute_angle_series(store, "mid_shoulder", "mid_hip", "vertical", "signed")

    ts = trial.time_axis_sec
    n_frames = len(ts)
    ev_map = {e.key: e for e in annotations.events if 0 <= e.frame < n_frames}

    # 1. Event snapshots across all active MetricResults
    sorted_events = sorted(
        [e for e in annotations.events if 0 <= e.frame < n_frames],
        key=lambda e: e.frame,
    )
    event_snapshots: list[dict[str, Any]] = []
    for ev in sorted_events:
        vals: dict[str, float | None] = {}
        for spec_id, mres in metrics.items():
            for s in mres.series:
                k = spec_id if len(mres.series) == 1 else f"{spec_id}_{s.key}"
                vals[k] = _safe_val(s.values, ev.frame)
        event_snapshots.append(
            {
                "key": ev.key,
                "label": ev.label,
                "frame": ev.frame,
                "time_sec": float(ts[ev.frame]),
                "values": vals,
            }
        )

    # 2. Approach step-by-step analysis
    sorted_steps = sorted(
        [s for s in annotations.steps if 0 <= s.frame < n_frames],
        key=lambda s: s.frame,
    )
    step_rows: list[dict[str, Any]] = []
    for i in range(1, len(sorted_steps)):
        s_prev = sorted_steps[i - 1]
        s_cur = sorted_steps[i]
        if s_cur.frame <= s_prev.frame:
            continue
        seg_vx = mh_vx[s_prev.frame : s_cur.frame + 1]
        fin_vx = seg_vx[np.isfinite(seg_vx)]
        vx_mean = float(np.mean(fin_vx)) if fin_vx.size > 0 else None
        vx_max = float(np.max(fin_vx)) if fin_vx.size > 0 else None
        vx_contact = _safe_val(mh_vx, s_cur.frame)
        x0 = _safe_val(mh_xy[:, 0], s_prev.frame)
        x1 = _safe_val(mh_xy[:, 0], s_cur.frame)
        step_len = float(x1 - x0) if (x0 is not None and x1 is not None) else None
        dur_s = float(ts[s_cur.frame] - ts[s_prev.frame])
        prev_vx = step_rows[-1]["vx_mean_mps"] if step_rows else None
        delta_vx = (
            float(vx_mean - prev_vx)
            if (vx_mean is not None and prev_vx is not None)
            else None
        )
        step_rows.append(
            {
                "step_index": i,
                "foot": s_cur.foot,
                "start_frame": s_prev.frame,
                "end_frame": s_cur.frame,
                "start_time_sec": float(ts[s_prev.frame]),
                "end_time_sec": float(ts[s_cur.frame]),
                "duration_s": dur_s,
                "step_length_m": step_len,
                "vx_mean_mps": vx_mean,
                "vx_max_mps": vx_max,
                "vx_at_contact_mps": vx_contact,
                "delta_vx_mps": delta_vx,
            }
        )

    vx_means = [r["vx_mean_mps"] for r in step_rows if r["vx_mean_mps"] is not None]
    step_lens = [r["step_length_m"] for r in step_rows if r["step_length_m"] is not None]
    approach_summary = {
        "step_count": len(step_rows),
        "peak_step_vx_mps": float(max(vx_means)) if vx_means else None,
        "final_step_vx_mps": float(vx_means[-1]) if vx_means else None,
        "mean_step_length_m": float(np.mean(step_lens)) if step_lens else None,
    }

    # 3. Takeoff summary
    takeoff_summary: dict[str, Any] = {}
    td_ev = ev_map.get("td")
    to_ev = ev_map.get("to")
    if td_ev is not None and to_ev is not None and to_ev.frame > td_ev.frame:
        td_f, to_f = td_ev.frame, to_ev.frame
        vx_td = _safe_val(mh_vx, td_f)
        vx_to = _safe_val(mh_vx, to_f)
        vy_td = _safe_val(mh_vy, td_f)
        vy_to = _safe_val(mh_vy, to_f)
        la_y_td = _safe_val(la_xy[:, 1], td_f)
        ra_y_td = _safe_val(ra_xy[:, 1], td_f)
        if la_y_td is not None and ra_y_td is not None:
            takeoff_leg = "L" if la_y_td <= ra_y_td else "R"
        else:
            takeoff_leg = "L"
        knee_arr = l_knee if takeoff_leg == "L" else r_knee
        knee_seg = knee_arr[td_f : to_f + 1]
        knee_fin = knee_seg[np.isfinite(knee_seg)]
        takeoff_summary = {
            "contact_time_ms": float((ts[to_f] - ts[td_f]) * 1000.0),
            "takeoff_leg": takeoff_leg,
            "vx_td_mps": vx_td,
            "vx_to_mps": vx_to,
            "delta_vx_mps": float(vx_to - vx_td) if (vx_td is not None and vx_to is not None) else None,
            "vy_td_mps": vy_td,
            "vy_to_mps": vy_to,
            "delta_vy_mps": float(vy_to - vy_td) if (vy_td is not None and vy_to is not None) else None,
            "takeoff_angle_deg": (
                float(np.degrees(np.arctan2(vy_to, vx_to)))
                if (vx_to is not None and vy_to is not None and abs(vx_to) > 1e-6)
                else None
            ),
            "knee_angle_td_deg": _safe_val(knee_arr, td_f),
            "knee_angle_min_deg": float(np.min(knee_fin)) if knee_fin.size > 0 else None,
            "knee_angle_to_deg": _safe_val(knee_arr, to_f),
            "trunk_lean_td_deg": _safe_val(trunk_lean, td_f),
            "trunk_lean_to_deg": _safe_val(trunk_lean, to_f),
        }

    # 4. Flight & Landing summary
    flight_summary: dict[str, Any] = {}
    apex_ev = ev_map.get("apex")
    land_ev = ev_map.get("landing")
    if apex_ev is not None or land_ev is not None or to_ev is not None:
        apex_h = _safe_val(mh_xy[:, 1], apex_ev.frame) if apex_ev else None
        flight_t = (
            float(ts[land_ev.frame] - ts[to_ev.frame])
            if (to_ev and land_ev and land_ev.frame > to_ev.frame)
            else None
        )
        land_knee = None
        land_reach = None
        land_trunk = None
        if land_ev is not None:
            lf = land_ev.frame
            lk = _safe_val(l_knee, lf)
            rk = _safe_val(r_knee, lf)
            knees = [k for k in (lk, rk) if k is not None]
            land_knee = float(min(knees)) if knees else None
            lax = _safe_val(la_xy[:, 0], lf)
            rax = _safe_val(ra_xy[:, 0], lf)
            mhx = _safe_val(mh_xy[:, 0], lf)
            ax_vals = [v for v in (lax, rax) if v is not None]
            if ax_vals and mhx is not None:
                land_reach = float(max(ax_vals) - mhx)
            land_trunk = _safe_val(trunk_lean, lf)
        flight_summary = {
            "flight_time_s": flight_t,
            "apex_height_m": apex_h,
            "landing_knee_angle_deg": land_knee,
            "landing_reach_m": land_reach,
            "landing_trunk_lean_deg": land_trunk,
        }

    return {
        "camera_role": annotations.camera_role,
        "approach_summary": approach_summary,
        "step_rows": step_rows,
        "takeoff_summary": takeoff_summary,
        "flight_summary": flight_summary,
        "event_snapshots": event_snapshots,
    }
