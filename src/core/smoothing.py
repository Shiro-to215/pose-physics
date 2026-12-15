from __future__ import annotations

from typing import Any

import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded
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
    """Zero-lag Butterworth filter with effective order and exact digital Winter (2009) correction."""
    n = len(values)
    if n <= 4 or fps <= 0:
        return values.copy()

    # Dual-pass sosfiltfilt doubles the single-pass filter order
    single_pass_order = max(1, int(round(max(2, effective_order) / 2.0)))
    nyq = 0.5 * fps
    fc_clamped = min(max(0.5, float(cutoff_hz)), 0.48 * fps)
    if winter_correction:
        c_inv = (2.0 ** 0.5 - 1.0) ** (-1.0 / (2.0 * single_pass_order))
        omega_c = float(np.tan(np.pi * fc_clamped / fps))
        cutoff = float((fps / np.pi) * np.arctan(omega_c * c_inv))
        cutoff = min(max(0.5, cutoff), 0.48 * fps)
    else:
        cutoff = fc_clamped
    if cutoff >= nyq:
        return values.copy()

    sos = butter(single_pass_order, cutoff / nyq, btype="low", output="sos")
    default_padlen = 3 * (
        2 * sos.shape[0] + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum())
    )
    padlen = min(default_padlen, n - 1)
    return sosfiltfilt(sos, values, padlen=padlen)


def _critically_damped_1d_run(
    values: np.ndarray,
    fps: float,
    cutoff_hz: float,
    effective_order: int,
    winter_correction: bool = True,
) -> np.ndarray:
    """Zero-lag critically damped filter (Robertson & Dowling 2003) with zero step overshoot."""
    n = len(values)
    if n <= 4 or fps <= 0:
        return values.copy()

    # k cascaded 1st-order real poles per pass -> 2*k poles after dual pass
    k = max(1, int(round(max(2, effective_order) / 2.0)))
    nyq = 0.5 * fps
    fc_clamped = min(max(0.5, float(cutoff_hz)), 0.45 * fps)
    if winter_correction:
        c_inv = (2.0 ** (1.0 / (2.0 * k)) - 1.0) ** -0.5
        omega_c = float(np.tan(np.pi * fc_clamped / fps))
        f0 = float((fps / np.pi) * np.arctan(omega_c * c_inv))
        f0 = min(max(0.5, f0), 0.48 * fps)
    else:
        f0 = fc_clamped
    if f0 >= nyq:
        return values.copy()

    sos1 = butter(1, f0 / nyq, btype="low", output="sos")
    sos = np.tile(sos1, (k, 1))
    default_padlen = 3 * (
        2 * sos.shape[0] + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum())
    )
    padlen = min(default_padlen, n - 1)
    return sosfiltfilt(sos, values, padlen=padlen)


def _build_difference_penalty_banded(n: int, order: int) -> np.ndarray:
    """Build lower-banded D_p^T D_p matrix of shape (order + 1, n) in O(n)."""
    stencil = (
        np.array([1.0, -2.0, 1.0], dtype=np.float64)
        if order == 2
        else np.array([-1.0, 3.0, -3.0, 1.0], dtype=np.float64)
    )
    ab_lower = np.zeros((order + 1, n), dtype=np.float64)
    for a in range(order + 1):
        for b in range(a, order + 1):
            ab_lower[b - a, a : n - order + a] += stencil[a] * stencil[b]
    return ab_lower


def _solve_whittaker_cholesky(
    values: np.ndarray,
    weights: np.ndarray,
    p_lower: np.ndarray,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve (diag(w) + lam * P) z = w * y via lower-banded Cholesky."""
    a_lower = lam * p_lower
    a_lower[0, :] += weights + 1e-12
    c_lower = cholesky_banded(a_lower, lower=True)
    z = cho_solve_banded((c_lower, True), weights * values)
    return z, c_lower


def _exact_banded_inv_diag(c_lower: np.ndarray) -> np.ndarray:
    """Compute exact diagonal of (L L^T)^-1 in O(n p^2) via Takahashi recursion."""
    p = c_lower.shape[0] - 1
    n = c_lower.shape[1]
    z_band = np.zeros((n, p + 1), dtype=np.float64)
    for i in range(n - 1, -1, -1):
        l_ii = float(c_lower[0, i])
        max_d = min(p, n - 1 - i)
        for d in range(max_d, 0, -1):
            s = 0.0
            for k in range(1, max_d + 1):
                l_ki = float(c_lower[k, i])
                if k <= d:
                    s += l_ki * z_band[i + k, d - k]
                else:
                    s += l_ki * z_band[i + d, k - d]
            z_band[i, d] = -s / l_ii
        s0 = 0.0
        for k in range(1, max_d + 1):
            s0 += float(c_lower[k, i]) * z_band[i, k]
        z_band[i, 0] = (1.0 / l_ii - s0) / l_ii
    return z_band[:, 0]


def _weighted_whittaker_1d_run(
    values: np.ndarray,
    weights: np.ndarray,
    fps: float,
    cutoff_hz: float,
    penalty_order: int = 2,
    robust_irls: bool = False,
    auto_gcv: bool = False,
) -> np.ndarray:
    """Solve O(N) confidence-weighted Whittaker spline (order 2 or 3) with GCV & IRLS."""
    n = len(values)
    p = 2 if penalty_order <= 2 else 3
    if n < max(5, p + 2) or fps <= 0:
        return values.copy()

    obs = weights > 0.0
    n_obs = int(np.sum(obs))
    if n_obs <= p + 1:
        return values.copy()

    w = np.where(obs, np.clip(weights, 0.0025, 1.0), 0.0).astype(np.float64)
    p_lower = _build_difference_penalty_banded(n, p)

    def _fc_to_lam(fc_val: float) -> float:
        fc_c = min(max(0.5, float(fc_val)), 0.45 * fps)
        return float((2.0 * np.sin(np.pi * fc_c / fps)) ** (-2.0 * p))

    if auto_gcv and n_obs >= p + 4:
        f_lo = max(2.0, 0.015 * fps)
        f_hi = min(35.0, 0.40 * fps)
        if f_hi <= f_lo:
            f_lo, f_hi = 1.0, max(2.0, 0.40 * fps)
        cand_f = np.geomspace(f_lo, f_hi, 20)
        best_gcv = np.inf
        best_f = float(cand_f[len(cand_f) // 2])
        n_obs_f = float(n_obs)

        for f_try in cand_f:
            lam_try = _fc_to_lam(float(f_try))
            try:
                z_try, c_low = _solve_whittaker_cholesky(values, w, p_lower, lam_try)
                inv_diag = _exact_banded_inv_diag(c_low)
            except np.linalg.LinAlgError:
                continue
            df = float(np.sum(w[obs] * inv_diag[obs]))
            rss = float(np.sum(w[obs] * (values[obs] - z_try[obs]) ** 2))
            denom = max(1e-6, 1.0 - df / n_obs_f)
            gcv = (rss / n_obs_f) / (denom * denom)
            if np.isfinite(gcv) and gcv < best_gcv:
                best_gcv = gcv
                best_f = float(f_try)

        # Local refinement around coarse GCV minimum
        ref_lo = max(f_lo, best_f * 0.78)
        ref_hi = min(f_hi, best_f * 1.28)
        for f_try in np.linspace(ref_lo, ref_hi, 6):
            lam_try = _fc_to_lam(float(f_try))
            try:
                z_try, c_low = _solve_whittaker_cholesky(values, w, p_lower, lam_try)
                inv_diag = _exact_banded_inv_diag(c_low)
            except np.linalg.LinAlgError:
                continue
            df = float(np.sum(w[obs] * inv_diag[obs]))
            rss = float(np.sum(w[obs] * (values[obs] - z_try[obs]) ** 2))
            denom = max(1e-6, 1.0 - df / n_obs_f)
            gcv = (rss / n_obs_f) / (denom * denom)
            if np.isfinite(gcv) and gcv < best_gcv:
                best_gcv = gcv
                best_f = float(f_try)

        lam = _fc_to_lam(best_f)
    else:
        lam = _fc_to_lam(cutoff_hz)

    try:
        z, _ = _solve_whittaker_cholesky(values, w, p_lower, lam)
    except np.linalg.LinAlgError:
        return values.copy()

    if robust_irls and n_obs >= p + 4:
        w_eff = w.copy()
        for _ in range(5):
            r_obs = values[obs] - z[obs]
            med_r = float(np.median(r_obs))
            mad = float(np.median(np.abs(r_obs - med_r)))
            scale = max(1.4826 * mad, 1e-5)
            u = (values - z) / (4.685 * scale)
            w_rob = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
            w_next = np.where(obs, w * w_rob, 0.0)
            if int(np.sum(w_next > 1e-6)) < p + 2:
                break
            if np.max(np.abs(w_next - w_eff)) < 1e-3:
                w_eff = w_next
                break
            w_eff = w_next
            try:
                z, _ = _solve_whittaker_cholesky(values, w_eff, p_lower, lam)
            except np.linalg.LinAlgError:
                break

    return z


def _rts_kalman_1d_run(
    values: np.ndarray,
    weights: np.ndarray,
    fps: float,
    cutoff_hz: float,
    adaptive: bool = True,
) -> np.ndarray:
    """Constant-acceleration Rauch-Tung-Striebel Kalman smoother with adaptive Q/R."""
    n = len(values)
    if n < 5 or fps <= 0:
        return values.copy()

    obs = (weights > 0.0) & np.isfinite(values)
    obs_idx = np.flatnonzero(obs)
    if len(obs_idx) < 4:
        return values.copy()

    dt = 1.0 / float(fps)
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt3 * dt
    dt5 = dt4 * dt

    F = np.array(
        [[1.0, dt, 0.5 * dt2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    Q_unit = np.array(
        [
            [dt5 / 20.0, dt4 / 8.0, dt3 / 6.0],
            [dt4 / 8.0, dt3 / 3.0, dt2 / 2.0],
            [dt3 / 6.0, dt2 / 2.0, dt],
        ],
        dtype=np.float64,
    )

    fc = min(max(0.5, float(cutoff_hz)), 0.45 * fps)
    wc = 2.0 * np.pi * fc
    R0 = 1.0
    q_base = R0 * (wc ** 6) * 0.25
    Q_base = q_base * Q_unit

    i0 = int(obs_idx[0])
    i1 = int(obs_idx[1])
    v0 = float(values[i1] - values[i0]) / max(dt, float(i1 - i0) * dt)
    x_filt = np.zeros((n, 3), dtype=np.float64)
    P_filt = np.zeros((n, 3, 3), dtype=np.float64)
    x_pred = np.zeros((n, 3), dtype=np.float64)
    P_pred = np.zeros((n, 3, 3), dtype=np.float64)

    x_cur = np.array([float(values[i0]), v0, 0.0], dtype=np.float64)
    P_cur = np.diag([R0, 100.0, 1000.0]).astype(np.float64)

    # First step
    x_pred[0] = x_cur
    P_pred[0] = P_cur
    if obs[0]:
        R_0 = R0 / max(float(weights[0]), 0.0025)
        S0 = P_cur[0, 0] + R_0
        K0 = P_cur[:, 0] / S0
        x_cur = x_cur + K0 * (float(values[0]) - x_cur[0])
        IKH0 = np.eye(3) - np.outer(K0, np.array([1.0, 0.0, 0.0]))
        P_cur = IKH0 @ P_cur @ IKH0.T + np.outer(K0, K0) * R_0
    x_filt[0] = x_cur
    P_filt[0] = P_cur

    eye3 = np.eye(3, dtype=np.float64)
    H_row = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    for t in range(1, n):
        xp = F @ x_cur
        Pp = F @ P_cur @ F.T + Q_base
        if not obs[t]:
            x_pred[t] = xp
            P_pred[t] = Pp
            x_filt[t] = xp
            P_filt[t] = Pp
            x_cur = xp
            P_cur = Pp
            continue

        wt = max(float(weights[t]), 0.0025)
        Rt = R0 / wt
        innov = float(values[t]) - float(xp[0])
        St = float(Pp[0, 0]) + Rt
        d2 = (innov * innov) / max(St, 1e-12)

        if adaptive and d2 > 9.0:
            if wt < 0.36:
                # Low-confidence outlier: inflate measurement noise R_t
                Rt *= d2 / 9.0
            else:
                # High-confidence physical impact: inflate process noise Q_t
                q_scale = min(50.0, d2 / 4.0)
                Pp = F @ P_cur @ F.T + q_scale * Q_base

        x_pred[t] = xp
        P_pred[t] = Pp
        St = float(Pp[0, 0]) + Rt
        K = Pp[:, 0] / max(St, 1e-12)
        x_cur = xp + K * innov
        IKH = eye3 - np.outer(K, H_row)
        P_cur = IKH @ Pp @ IKH.T + np.outer(K, K) * Rt
        x_filt[t] = x_cur
        P_filt[t] = P_cur

    # Backward Rauch-Tung-Striebel pass
    x_smooth = np.copy(x_filt)
    for t in range(n - 2, -1, -1):
        try:
            G = np.linalg.solve(P_pred[t + 1].T, (P_filt[t] @ F.T).T).T
        except np.linalg.LinAlgError:
            G = (P_filt[t] @ F.T) @ np.linalg.pinv(P_pred[t + 1])
        x_smooth[t] = x_filt[t] + G @ (x_smooth[t + 1] - x_pred[t + 1])

    return x_smooth[:, 0]


COCO17_BONE_EDGES: tuple[tuple[int, int], ...] = (
    (5, 11),
    (6, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
)


def _apply_bone_length_regularization(
    xy: np.ndarray,
    valid_mask: np.ndarray,
    scores: np.ndarray | None,
    interpolated_mask: np.ndarray | None,
    weight: float = 0.25,
) -> np.ndarray:
    """Soft 2D bone-length regularization with confidence weighting and 3% foreshortening dead-zone."""
    t_len, n_kp, _ = xy.shape
    if n_kp < 17 or weight <= 0.0:
        return xy

    out = xy.copy()
    orig = xy.copy()
    fin = valid_mask & np.isfinite(out[..., 0]) & np.isfinite(out[..., 1])

    # Higher anchor weight = joint stays closer to original smoothed position
    if scores is not None:
        s_clean = np.where(np.isfinite(scores), scores, 0.25)
        anchor = np.clip(s_clean, 0.10, 1.0)
    else:
        anchor = np.ones((t_len, n_kp), dtype=np.float64)
    if interpolated_mask is not None:
        anchor = np.where(interpolated_mask, np.minimum(anchor, 0.15), anchor)

    edge_refs: list[tuple[int, int, float]] = []
    for a, b in COCO17_BONE_EDGES:
        both = fin[:, a] & fin[:, b]
        if int(np.sum(both)) < 5:
            continue
        lengths = np.linalg.norm(orig[both, a] - orig[both, b], axis=1)
        l_ref = float(np.median(lengths))
        if l_ref >= 1e-3:
            edge_refs.append((a, b, l_ref))

    if not edge_refs:
        return out

    alpha = float(weight) / (1.0 + float(weight))
    step_scale = 0.35 * alpha

    for _ in range(10):
        for a, b, l_ref in edge_refs:
            both = fin[:, a] & fin[:, b]
            if not np.any(both):
                continue
            diff = out[both, a] - out[both, b]
            dist = np.linalg.norm(diff, axis=1)
            safe = dist > 1e-6
            if not np.any(safe):
                continue
            err = dist - l_ref
            tol = 0.03 * l_ref
            excess = np.sign(err) * np.maximum(0.0, np.abs(err) - tol)
            u = np.zeros_like(diff)
            u[safe] = diff[safe] / dist[safe, None]

            wa = anchor[both, a]
            wb = anchor[both, b]
            inv_a = 1.0 / wa
            inv_b = 1.0 / wb
            inv_sum = inv_a + inv_b
            corr_vec = (step_scale * excess)[:, None] * u
            out[both, a] -= (inv_a / inv_sum)[:, None] * corr_vec
            out[both, b] += (inv_b / inv_sum)[:, None] * corr_vec

        # Soft anchor pull toward original smoothed coordinates
        pull = 0.12 * (1.0 - alpha)
        out[fin] = (1.0 - pull) * out[fin] + pull * orig[fin]

    return out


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

    if cfg.method == "critically_damped":
        return _critically_damped_1d_run(
            values,
            fps=fps,
            cutoff_hz=cutoff_hz,
            effective_order=cfg.order,
            winter_correction=cfg.winter_correction,
        )

    if cfg.method == "weighted_whittaker":
        w = np.ones(n, dtype=np.float64) if weights is None else weights
        return _weighted_whittaker_1d_run(
            values,
            w,
            fps=fps,
            cutoff_hz=cutoff_hz,
            penalty_order=cfg.whittaker_order,
            robust_irls=cfg.whittaker_robust,
            auto_gcv=cfg.whittaker_auto_gcv,
        )

    if cfg.method == "rts_kalman":
        w = np.ones(n, dtype=np.float64) if weights is None else weights
        return _rts_kalman_1d_run(
            values,
            w,
            fps=fps,
            cutoff_hz=cutoff_hz,
            adaptive=cfg.kalman_adaptive,
        )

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
    interpolated_mask: np.ndarray | None = None,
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

            seg_len = end - start
            if scores is not None:
                raw_s = np.where(np.isfinite(scores[start:end, j]), scores[start:end, j], 0.25)
                seg_w = np.clip(raw_s, 0.05, 1.0) ** 2
            else:
                seg_w = np.ones(seg_len, dtype=np.float64)

            if (
                interpolated_mask is not None
                and cfg.method in ("weighted_whittaker", "rts_kalman")
            ):
                interp_seg = interpolated_mask[start:end, j]
                seg_w = np.where(interp_seg, 0.0, seg_w)

            for d in range(n_dim):
                out[start:end, j, d] = _smooth_1d_run(
                    seg_xy[:, d],
                    fps=fps,
                    cfg=cfg,
                    cutoff_hz=cutoff_j,
                    weights=seg_w,
                )

    if cfg.bone_length_reg and cfg.bone_length_weight > 0.0 and cfg.method != "none":
        out = _apply_bone_length_regularization(
            out,
            valid_mask=valid_mask,
            scores=scores,
            interpolated_mask=interpolated_mask,
            weight=cfg.bone_length_weight,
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
    if cfg.method == "critically_damped":
        if cfg.use_body_group_cutoffs:
            t = cfg.group_cutoffs_hz.get("trunk", cfg.cutoff_hz)
            m = cfg.group_cutoffs_hz.get("mid", cfg.cutoff_hz)
            d = cfg.group_cutoffs_hz.get("distal", cfg.cutoff_hz)
            return f"臨界減衰 (部位別 {t:g}/{m:g}/{d:g} Hz)"
        return f"臨界減衰 ({cfg.cutoff_hz:g} Hz)"
    if cfg.method == "weighted_whittaker":
        tags: list[str] = []
        if cfg.whittaker_order >= 3:
            tags.append("5次")
        if cfg.whittaker_robust:
            tags.append("ロバスト")
        if cfg.whittaker_auto_gcv:
            tags.append("GCV自動")
        tag_str = f"{','.join(tags)} " if tags else ""
        if cfg.whittaker_auto_gcv:
            return f"Whittaker ({tag_str.strip()})"
        if cfg.use_body_group_cutoffs:
            t = cfg.group_cutoffs_hz.get("trunk", cfg.cutoff_hz)
            m = cfg.group_cutoffs_hz.get("mid", cfg.cutoff_hz)
            d = cfg.group_cutoffs_hz.get("distal", cfg.cutoff_hz)
            return f"Whittaker ({tag_str}部位別 {t:g}/{m:g}/{d:g} Hz)"
        return f"Whittaker ({tag_str}{cfg.cutoff_hz:g} Hz)"
    if cfg.method == "rts_kalman":
        tag = "適応" if cfg.kalman_adaptive else "標準"
        if cfg.use_body_group_cutoffs:
            t = cfg.group_cutoffs_hz.get("trunk", cfg.cutoff_hz)
            m = cfg.group_cutoffs_hz.get("mid", cfg.cutoff_hz)
            d = cfg.group_cutoffs_hz.get("distal", cfg.cutoff_hz)
            return f"RTSカルマン ({tag}・部位別 {t:g}/{m:g}/{d:g} Hz)"
        return f"RTSカルマン ({tag} {cfg.cutoff_hz:g} Hz)"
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
    interpolated_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run multiple smoothing configurations on the same coordinates for comparison."""
    results: dict[str, np.ndarray] = {}
    for cfg in configs:
        results[smoothing_label(cfg)] = smooth_trajectory(
            xy,
            valid_mask,
            fps,
            cfg,
            scores=scores,
            interpolated_mask=interpolated_mask,
        )
    return results


def _build_residual_cutoff_grid(fps: float) -> list[float]:
    max_f = 0.44 * float(fps)
    if max_f <= 4.0:
        return []
    candidates: list[float] = []
    for f in range(2, 13, 1):
        candidates.append(float(f))
    for f in range(14, 31, 2):
        candidates.append(float(f))
    for f in range(35, int(np.floor(max_f)) + 1, 5):
        candidates.append(float(f))
    top_f = float(int(np.floor(max_f)))
    if candidates and top_f - candidates[-1] >= 3.0:
        candidates.append(top_f)
    return [f for f in candidates if f < 0.45 * fps]


def _fit_winter_noise_line(
    cutoffs: list[float],
    rms_vals: list[float],
) -> tuple[float | None, float | None, float | None, float | None]:
    """Select optimal high-frequency linear tail via R^2 and find Winter cutoff intersection."""
    m = len(cutoffs)
    if m < 4:
        return None, None, None, None

    f_arr = np.asarray(cutoffs, dtype=np.float64)
    r_arr = np.asarray(rms_vals, dtype=np.float64)

    best_score = -np.inf
    best_fit: tuple[float, float, float] | None = None
    k_start = max(1, m // 3)
    k_end = m - 3

    for k in range(k_start, k_end):
        tf = f_arr[k:]
        tr = r_arr[k:]
        slope, intercept = np.polyfit(tf, tr, 1)
        if slope >= -1e-6 or intercept <= 0.0:
            continue
        pred = slope * tf + intercept
        ss_res = float(np.sum((tr - pred) ** 2))
        ss_tot = float(np.sum((tr - np.mean(tr)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12) if ss_tot > 1e-12 else 0.0
        # Slight preference for longer tail when R^2 is tied
        score = r2 + 0.002 * len(tf)
        if score > best_score:
            best_score = score
            best_fit = (float(slope), float(intercept), float(r2))

    if best_fit is None:
        tail_idx = max(1, m - max(4, m // 3))
        tf = f_arr[tail_idx:]
        tr = r_arr[tail_idx:]
        slope_f, intercept_f = np.polyfit(tf, tr, 1)
        pred = slope_f * tf + intercept_f
        ss_res = float(np.sum((tr - pred) ** 2))
        ss_tot = float(np.sum((tr - np.mean(tr)) ** 2))
        r2_f = 1.0 - ss_res / max(ss_tot, 1e-12) if ss_tot > 1e-12 else 0.0
        slope, intercept, r2 = float(slope_f), float(intercept_f), float(r2_f)
    else:
        slope, intercept, r2 = best_fit

    intercept_val = max(intercept, float(r_arr[-1]))
    rec_hz = float(f_arr[-1])
    for idx in range(m):
        if r_arr[idx] <= intercept_val:
            if idx == 0:
                rec_hz = float(f_arr[0])
            else:
                r0, r1 = float(r_arr[idx - 1]), float(r_arr[idx])
                f0, f1 = float(f_arr[idx - 1]), float(f_arr[idx])
                if r0 > r1:
                    t = (r0 - intercept_val) / (r0 - r1)
                    rec_hz = f0 + float(np.clip(t, 0.0, 1.0)) * (f1 - f0)
                else:
                    rec_hz = f1
            break

    return float(rec_hz), float(slope), float(intercept), float(r2)


def _residual_autocorr_score(res: np.ndarray, max_lag: int) -> float:
    """Challis (1999) sum of squared normalized autocorrelation coefficients."""
    n = len(res)
    if n <= max_lag + 2:
        return 0.0
    centered = res - float(np.mean(res))
    var = float(np.dot(centered, centered))
    if var <= 1e-15:
        return 0.0
    score = 0.0
    for lag in range(1, max_lag + 1):
        rho = float(np.dot(centered[:-lag], centered[lag:])) / var
        score += rho * rho
    return score


def compute_winter_residual_analysis(
    xy_m: np.ndarray,
    valid_mask: np.ndarray,
    fps: float,
    point_name: str,
    active_slice: slice,
    effective_order: int = 4,
    winter_correction: bool = True,
    interpolated_mask: np.ndarray | None = None,
    hampel_enabled: bool = False,
    hampel_window_ms: float = 35.0,
    hampel_n_sigma: float = 3.0,
    include_group_recommendations: bool = True,
) -> dict[str, Any]:
    """Compute Winter (2009) residual analysis + Challis (1999) autocorrelation cutoff."""
    from src.metrics.virtual_points import PointStore

    interp_arr = interpolated_mask if interpolated_mask is not None else np.zeros_like(valid_mask)
    store = PointStore(xy_m, valid_mask, interp_arr)
    pts_xy, pts_valid, pts_interp = store.get(point_name)
    a_start, a_end = active_slice.start, active_slice.stop
    if a_end > a_start:
        pts_xy = pts_xy[a_start:a_end]
        pts_valid = pts_valid[a_start:a_end]
        pts_interp = pts_interp[a_start:a_end]

    runs = _contiguous_true_runs(pts_valid)
    cutoffs = _build_residual_cutoff_grid(fps)
    if len(cutoffs) < 4 or not runs:
        empty: dict[str, Any] = {
            "cutoffs_hz": [],
            "rms_x_mm": [],
            "rms_y_mm": [],
            "rms_total_mm": [],
            "recommended_hz": None,
            "recommended_hz_x": None,
            "recommended_hz_y": None,
            "noise_line_slope": None,
            "noise_line_intercept_mm": None,
            "noise_line_r2": None,
            "challis_scores": [],
            "challis_recommended_hz": None,
        }
        if include_group_recommendations:
            empty["group_recommendations"] = {
                "trunk": {"winter_hz": None, "challis_hz": None},
                "mid": {"winter_hz": None, "challis_hz": None},
                "distal": {"winter_hz": None, "challis_hz": None},
            }
        return empty

    pre_runs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for s, e in runs:
        if e - s <= 4:
            continue
        seg = pts_xy[s:e]
        if hampel_enabled:
            seg = _hampel_2d_run(seg, fps=fps, window_ms=hampel_window_ms, n_sigma=hampel_n_sigma)
        obs_seg = ~pts_interp[s:e]
        if not np.any(obs_seg):
            obs_seg = np.ones(e - s, dtype=bool)
        pre_runs.append((seg[:, 0], seg[:, 1], obs_seg))

    rms_x_list: list[float] = []
    rms_y_list: list[float] = []
    rms_tot_list: list[float] = []
    challis_scores: list[float] = []

    for fc in cutoffs:
        rx_list: list[np.ndarray] = []
        ry_list: list[np.ndarray] = []
        for sx, sy, obs_seg in pre_runs:
            fx = _butterworth_1d_run(sx, fps, fc, effective_order, winter_correction)
            fy = _butterworth_1d_run(sy, fps, fc, effective_order, winter_correction)
            rx_list.append((sx - fx)[obs_seg])
            ry_list.append((sy - fy)[obs_seg])

        if rx_list:
            rx_all = np.concatenate(rx_list)
            ry_all = np.concatenate(ry_list)
            mx = float(np.mean(rx_all ** 2))
            my = float(np.mean(ry_all ** 2))
            rms_x_list.append(1000.0 * float(np.sqrt(mx)))
            rms_y_list.append(1000.0 * float(np.sqrt(my)))
            rms_tot_list.append(1000.0 * float(np.sqrt(0.5 * (mx + my))))
            max_lag = min(10, max(3, len(rx_all) // 12))
            sc_x = _residual_autocorr_score(rx_all, max_lag)
            sc_y = _residual_autocorr_score(ry_all, max_lag)
            challis_scores.append(0.5 * (sc_x + sc_y))
        else:
            rms_x_list.append(0.0)
            rms_y_list.append(0.0)
            rms_tot_list.append(0.0)
            challis_scores.append(0.0)

    rec_tot, slope, intercept, r2 = _fit_winter_noise_line(cutoffs, rms_tot_list)
    rec_x, _, _, _ = _fit_winter_noise_line(cutoffs, rms_x_list)
    rec_y, _, _, _ = _fit_winter_noise_line(cutoffs, rms_y_list)

    # Challis (1999): pick fc minimizing autocorrelation score within physical upper bound
    max_challis_f = min(35.0, 0.35 * fps)
    valid_c_idx = [i for i, f in enumerate(cutoffs) if f <= max_challis_f]
    if not valid_c_idx:
        valid_c_idx = list(range(len(cutoffs)))
    best_c_idx = min(valid_c_idx, key=lambda i: challis_scores[i])
    challis_rec_hz = float(cutoffs[best_c_idx])

    result: dict[str, Any] = {
        "cutoffs_hz": cutoffs,
        "rms_x_mm": rms_x_list,
        "rms_y_mm": rms_y_list,
        "rms_total_mm": rms_tot_list,
        "recommended_hz": rec_tot,
        "recommended_hz_x": rec_x,
        "recommended_hz_y": rec_y,
        "noise_line_slope": slope,
        "noise_line_intercept_mm": intercept,
        "noise_line_r2": r2,
        "challis_scores": challis_scores,
        "challis_recommended_hz": challis_rec_hz,
    }

    if include_group_recommendations:
        def _avg_rec(p_names: list[str]) -> dict[str, float | None]:
            w_vals: list[float] = []
            c_vals: list[float] = []
            for pn in p_names:
                sub = compute_winter_residual_analysis(
                    xy_m,
                    valid_mask,
                    fps,
                    pn,
                    active_slice,
                    effective_order=effective_order,
                    winter_correction=winter_correction,
                    interpolated_mask=interpolated_mask,
                    hampel_enabled=hampel_enabled,
                    hampel_window_ms=hampel_window_ms,
                    hampel_n_sigma=hampel_n_sigma,
                    include_group_recommendations=False,
                )
                if sub["recommended_hz"] is not None:
                    w_vals.append(float(sub["recommended_hz"]))
                if sub["challis_recommended_hz"] is not None:
                    c_vals.append(float(sub["challis_recommended_hz"]))
            return {
                "winter_hz": round(float(np.mean(w_vals)), 1) if w_vals else None,
                "challis_hz": round(float(np.mean(c_vals)), 1) if c_vals else None,
            }

        result["group_recommendations"] = {
            "trunk": _avg_rec(["mid_hip"]),
            "mid": _avg_rec(["left_knee", "right_knee"]),
            "distal": _avg_rec(["left_ankle", "right_ankle"]),
        }

    return result
