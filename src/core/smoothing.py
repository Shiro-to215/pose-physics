from __future__ import annotations

from typing import Any

import numpy as np
from scipy.linalg import solve_banded
from scipy.signal import butter, savgol_filter, sosfiltfilt

from src.io.pose_loader import COCO17_NAMES
from src.models.config import SmoothingConfig

# Body-segment group mapping for COCO-17 keypoints
KEYPOINT_GROUP_BY_INDEX: dict[int, str] = {
    0: "trunk",   # nose
    1: "trunk",   # left_eye
    2: "trunk",   # right_eye
    3: "trunk",   # left_ear
    4: "trunk",   # right_ear
    5: "trunk",   # left_shoulder
    6: "trunk",   # right_shoulder
    7: "mid",     # left_elbow
    8: "mid",     # right_elbow
    9: "distal",  # left_wrist
    10: "distal", # right_wrist
    11: "trunk",  # left_hip
    12: "trunk",  # right_hip
    13: "mid",    # left_knee
    14: "mid",    # right_knee
    15: "distal", # left_ankle
    16: "distal", # right_ankle
}

POINT_GROUP_BY_NAME: dict[str, str] = {
    **{name: KEYPOINT_GROUP_BY_INDEX[i] for i, name in enumerate(COCO17_NAMES)},
    "mid_hip": "trunk",
    "mid_shoulder": "trunk",
    "mid_ankle": "distal",
}


def _contiguous_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            start = i
            while i < n and mask[i]:
                i += 1
            runs.append((start, i))
        else:
            i += 1
    return runs


def _odd_window_frames(window_ms: float, fps: float, min_len: int) -> int:
    raw = max(min_len, int(round((window_ms / 1000.0) * fps)))
    if raw % 2 == 0:
        raw += 1
    return raw


def _hampel_2d_run(
    xy_seg: np.ndarray,
    fps: float,
    window_ms: float,
    n_sigma: float,
) -> np.ndarray:
    """Replace transient 2D spikes using linear-detrended left/right median prediction + MAD."""
    n = xy_seg.shape[0]
    if n < 5:
        return xy_seg.copy()
    half = max(2, int(round((window_ms / 1000.0) * fps)) // 2)
    out = xy_seg.copy()
    for i in range(1, n - 1):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        left_idx = np.arange(lo, i)
        right_idx = np.arange(i + 1, hi)
        if len(left_idx) == 0 or len(right_idx) == 0:
            continue
        l_med = np.median(xy_seg[left_idx], axis=0)
        r_med = np.median(xy_seg[right_idx], axis=0)
        tl = float(np.median(left_idx))
        tr = float(np.median(right_idx))
        slope = (r_med - l_med) / max(1e-9, tr - tl)

        idx_all = np.arange(lo, hi, dtype=np.float64)[:, None]
        trend = l_med + slope * (idx_all - tl)
        res = np.linalg.norm(xy_seg[lo:hi] - trend, axis=1)
        res_other = np.delete(res, i - lo)
        med_res = float(np.median(res_other))
        mad = float(np.median(np.abs(res_other - med_res)))
        scale = max(1.4826 * mad, 1e-4)

        pred_i = l_med + slope * (i - tl)
        dist_i = float(np.linalg.norm(xy_seg[i] - pred_i))
        if dist_i > med_res + n_sigma * scale:
            out[i] = pred_i
    return out


def _butterworth_1d_run(
    values: np.ndarray,
    fps: float,
    cutoff_hz: float,
    effective_order: int,
    winter_correction: bool,
) -> np.ndarray:
    """Zero-lag Butterworth filter with effective order and optional Winter (2009) correction."""
    n = len(values)
    if n <= 4 or fps <= 0:
        return values.copy()

    # Dual-pass sosfiltfilt doubles the single-pass filter order
    single_pass_order = max(1, int(round(max(2, effective_order) / 2.0)))
    corr = (
        (2.0 ** 0.5 - 1.0) ** (-1.0 / (2.0 * single_pass_order))
        if winter_correction
        else 1.0
    )
    nyq = 0.5 * fps
    cutoff = min(max(0.5, cutoff_hz * corr), 0.48 * fps)
    if cutoff >= nyq:
        return values.copy()

    sos = butter(single_pass_order, cutoff / nyq, btype="low", output="sos")
    default_padlen = 3 * (
        2 * sos.shape[0] + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum())
    )
    padlen = min(default_padlen, n - 1)
    return sosfiltfilt(sos, values, padlen=padlen)


def _weighted_whittaker_1d_run(
    values: np.ndarray,
    weights: np.ndarray,
    fps: float,
    cutoff_hz: float,
) -> np.ndarray:
    """Solve O(N) confidence-weighted 2nd-order Whittaker spline parameterized by cutoff Hz."""
    n = len(values)
    if n < 5 or fps <= 0:
        return values.copy()

    fc = min(max(0.5, cutoff_hz), 0.45 * fps)
    # Half-power (-6 dB amplitude = 0.5) equivalent smoothness parameter
    lam = (2.0 * np.sin(np.pi * fc / fps)) ** -4.0

    w = np.clip(weights, 0.0025, 1.0)
    d0 = np.full(n, 6.0, dtype=np.float64)
    d0[0] = 1.0
    d0[-1] = 1.0
    d0[1] = 5.0
    d0[-2] = 5.0

    d1 = np.full(n - 1, -4.0, dtype=np.float64)
    d1[0] = -2.0
    d1[-1] = -2.0

    ab = np.zeros((5, n), dtype=np.float64)
    ab[0, 2:] = lam
    ab[1, 1:] = lam * d1
    ab[2, :] = w + lam * d0
    ab[3, :-1] = lam * d1
    ab[4, :-2] = lam
    return solve_banded((2, 2), ab, w * values)


def _smooth_1d_run(
    values: np.ndarray,
    fps: float,
    cfg: SmoothingConfig,
    cutoff_hz: float,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    n = len(values)
    if n < 3 or cfg.method == "none":
        return values.copy()

    if cfg.method == "butterworth":
        return _butterworth_1d_run(
            values,
            fps=fps,
            cutoff_hz=cutoff_hz,
            effective_order=cfg.order,
            winter_correction=cfg.winter_correction,
        )

    if cfg.method == "weighted_whittaker":
        w = np.ones(n, dtype=np.float64) if weights is None else weights
        return _weighted_whittaker_1d_run(values, w, fps=fps, cutoff_hz=cutoff_hz)

    if cfg.method == "savgol":
        poly = max(1, cfg.polyorder)
        win = _odd_window_frames(cfg.window_ms, fps, min_len=poly + 2)
        if win > n:
            win = n if n % 2 == 1 else n - 1
        if win <= poly or win < 3:
            return values.copy()
        return savgol_filter(values, window_length=win, polyorder=poly, mode="interp")

    if cfg.method == "moving_average":
        win = _odd_window_frames(cfg.window_ms, fps, min_len=3)
        if win > n:
            win = n if n % 2 == 1 else n - 1
        if win < 3:
            return values.copy()
        half = win // 2
        padded = np.pad(values, (half, half), mode="edge")
        kernel = np.ones(win, dtype=np.float64) / float(win)
        return np.convolve(padded, kernel, mode="valid")

    raise ValueError(f"Unsupported smoothing method: {cfg.method}")


def resolve_cutoff_for_keypoint(cfg: SmoothingConfig, keypoint_idx: int) -> float:
    if not cfg.use_body_group_cutoffs:
        return float(cfg.cutoff_hz)
    grp = KEYPOINT_GROUP_BY_INDEX.get(keypoint_idx, "mid")
    return float(cfg.group_cutoffs_hz.get(grp, cfg.cutoff_hz))


def resolve_cutoff_for_point(cfg: SmoothingConfig, point_name: str) -> float:
    if not cfg.use_body_group_cutoffs:
        return float(cfg.cutoff_hz)
    grp = POINT_GROUP_BY_NAME.get(point_name, "mid")
    return float(cfg.group_cutoffs_hz.get(grp, cfg.cutoff_hz))


def smooth_trajectory(
    xy: np.ndarray,
    valid_mask: np.ndarray,
    fps: float,
    cfg: SmoothingConfig,
    scores: np.ndarray | None = None,
) -> np.ndarray:
    """Smooth (T, J, 2) real-space coordinates per contiguous valid segment."""
    out = np.full_like(xy, np.nan, dtype=np.float64)
    _, n_kp, n_dim = xy.shape

    for j in range(n_kp):
        mask_j = valid_mask[:, j] & np.isfinite(xy[:, j, 0]) & np.isfinite(xy[:, j, 1])
        cutoff_j = resolve_cutoff_for_keypoint(cfg, j)
        for start, end in _contiguous_true_runs(mask_j):
            seg_xy = xy[start:end, j, :]
            if cfg.hampel_enabled:
                seg_xy = _hampel_2d_run(
                    seg_xy, fps=fps, window_ms=cfg.hampel_window_ms, n_sigma=cfg.hampel_n_sigma
                )
            if cfg.method == "none":
                out[start:end, j, :] = seg_xy
                continue

            seg_w: np.ndarray | None = None
            if scores is not None:
                raw_s = np.where(np.isfinite(scores[start:end, j]), scores[start:end, j], 0.25)
                seg_w = np.clip(raw_s, 0.05, 1.0) ** 2

            for d in range(n_dim):
                out[start:end, j, d] = _smooth_1d_run(
                    seg_xy[:, d],
                    fps=fps,
                    cfg=cfg,
                    cutoff_hz=cutoff_j,
                    weights=seg_w,
                )
    return out


def smoothing_label(cfg: SmoothingConfig) -> str:
    if cfg.method == "butterworth":
        if cfg.use_body_group_cutoffs:
            t = cfg.group_cutoffs_hz.get("trunk", cfg.cutoff_hz)
            m = cfg.group_cutoffs_hz.get("mid", cfg.cutoff_hz)
            d = cfg.group_cutoffs_hz.get("distal", cfg.cutoff_hz)
            return f"Butterworth (部位別 {t:g}/{m:g}/{d:g} Hz)"
        return f"Butterworth ({cfg.cutoff_hz:g} Hz)"
    if cfg.method == "weighted_whittaker":
        if cfg.use_body_group_cutoffs:
            t = cfg.group_cutoffs_hz.get("trunk", cfg.cutoff_hz)
            m = cfg.group_cutoffs_hz.get("mid", cfg.cutoff_hz)
            d = cfg.group_cutoffs_hz.get("distal", cfg.cutoff_hz)
            return f"信頼度重み付き (部位別 {t:g}/{m:g}/{d:g} Hz)"
        return f"信頼度重み付き ({cfg.cutoff_hz:g} Hz)"
    if cfg.method == "savgol":
        return f"Savitzky-Golay ({cfg.window_ms:g} ms)"
    if cfg.method == "moving_average":
        return f"移動平均 ({cfg.window_ms:g} ms)"
    return "生データ (なし)"


def compare_smoothers(
    xy: np.ndarray,
    valid_mask: np.ndarray,
    fps: float,
    configs: list[SmoothingConfig],
    scores: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run multiple smoothing configurations on the same coordinates for comparison."""
    results: dict[str, np.ndarray] = {}
    for cfg in configs:
        results[smoothing_label(cfg)] = smooth_trajectory(
            xy, valid_mask, fps, cfg, scores=scores
        )
    return results


def compute_winter_residual_analysis(
    xy_m: np.ndarray,
    valid_mask: np.ndarray,
    fps: float,
    point_name: str,
    active_slice: slice,
    effective_order: int = 4,
    winter_correction: bool = True,
) -> dict[str, Any]:
    """Compute Winter (2009) residual RMS vs Butterworth cutoff frequency for a target point."""
    from src.metrics.virtual_points import PointStore

    store = PointStore(xy_m, valid_mask, np.zeros_like(valid_mask))
    pts_xy, pts_valid, _ = store.get(point_name)
    a_start, a_end = active_slice.start, active_slice.stop
    if a_end > a_start:
        pts_xy = pts_xy[a_start:a_end]
        pts_valid = pts_valid[a_start:a_end]

    runs = _contiguous_true_runs(pts_valid)
    base_candidates = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 25, 30]
    cutoffs = [float(f) for f in base_candidates if f < 0.42 * fps]
    if len(cutoffs) < 4 or not runs:
        return {
            "cutoffs_hz": [],
            "rms_x_mm": [],
            "rms_y_mm": [],
            "rms_total_mm": [],
            "recommended_hz": None,
            "noise_line_slope": None,
            "noise_line_intercept_mm": None,
        }

    rms_x_list: list[float] = []
    rms_y_list: list[float] = []
    rms_tot_list: list[float] = []

    for fc in cutoffs:
        sq_x: list[np.ndarray] = []
        sq_y: list[np.ndarray] = []
        for s, e in runs:
            if e - s <= 4:
                continue
            sx = pts_xy[s:e, 0]
            sy = pts_xy[s:e, 1]
            fx = _butterworth_1d_run(sx, fps, fc, effective_order, winter_correction)
            fy = _butterworth_1d_run(sy, fps, fc, effective_order, winter_correction)
            sq_x.append((sx - fx) ** 2)
            sq_y.append((sy - fy) ** 2)
        if sq_x:
            mx = float(np.mean(np.concatenate(sq_x)))
            my = float(np.mean(np.concatenate(sq_y)))
            rms_x_list.append(1000.0 * float(np.sqrt(mx)))
            rms_y_list.append(1000.0 * float(np.sqrt(my)))
            rms_tot_list.append(1000.0 * float(np.sqrt(0.5 * (mx + my))))
        else:
            rms_x_list.append(0.0)
            rms_y_list.append(0.0)
            rms_tot_list.append(0.0)

    # Fit Winter noise regression line on the upper-frequency tail
    tail_idx = max(1, len(cutoffs) - max(4, len(cutoffs) // 3))
    tail_f = np.array(cutoffs[tail_idx:], dtype=np.float64)
    tail_r = np.array(rms_tot_list[tail_idx:], dtype=np.float64)
    slope, intercept = np.polyfit(tail_f, tail_r, 1)
    intercept_val = max(float(intercept), float(rms_tot_list[-1]))

    rec_hz = cutoffs[-1]
    for f, r in zip(cutoffs, rms_tot_list):
        if r <= intercept_val:
            rec_hz = f
            break

    return {
        "cutoffs_hz": cutoffs,
        "rms_x_mm": rms_x_list,
        "rms_y_mm": rms_y_list,
        "rms_total_mm": rms_tot_list,
        "recommended_hz": float(rec_hz),
        "noise_line_slope": float(slope),
        "noise_line_intercept_mm": float(intercept),
    }
