from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from src.models.config import PreprocessConfig
from src.models.trial import (
    REASON_EDGE_MARGIN,
    REASON_HIGH_FLIP,
    REASON_JUMP,
    REASON_LOW_SCORE,
    REASON_MISSING,
    PoseTrial,
)


def _find_false_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return (start, end) slices of contiguous False runs strictly bounded by True values."""
    true_idx = np.flatnonzero(mask)
    if len(true_idx) < 2:
        return []
    first_true = int(true_idx[0])
    last_true = int(true_idx[-1])
    runs: list[tuple[int, int]] = []
    i = first_true
    while i <= last_true:
        if not mask[i]:
            start = i
            while i <= last_true and not mask[i]:
                i += 1
            runs.append((start, i))
        else:
            i += 1
    return runs


def preprocess_trial(trial: PoseTrial, cfg: PreprocessConfig) -> PoseTrial:
    """Apply per-keypoint outlier filtering and interior gap interpolation."""
    t_len, n_kp, _ = trial.raw_xy_px.shape
    raw_xy = trial.raw_xy_px.astype(np.float64, copy=True)
    scores = trial.scores
    width, height = trial.image_size

    frame_has_any = ~np.all(np.isnan(raw_xy), axis=(1, 2))
    valid_frames = np.flatnonzero(frame_has_any)
    if len(valid_frames) == 0:
        active_slice = slice(0, 0)
    else:
        active_slice = slice(int(valid_frames[0]), int(valid_frames[-1]) + 1)

    is_missing = np.isnan(raw_xy[..., 0]) | np.isnan(raw_xy[..., 1])
    reasons = np.zeros((t_len, n_kp), dtype=np.uint8)
    reasons[is_missing] |= REASON_MISSING

    present = ~is_missing
    low_score = present & (np.isnan(scores) | (scores < cfg.min_score))
    reasons[low_score] |= REASON_LOW_SCORE

    if trial.flip_consistency_px is not None and cfg.max_flip_px > 0:
        high_flip = present & np.isfinite(trial.flip_consistency_px) & (
            trial.flip_consistency_px > cfg.max_flip_px
        )
        reasons[high_flip] |= REASON_HIGH_FLIP

    if cfg.max_jump_px > 0:
        jump_mask = np.zeros((t_len, n_kp), dtype=bool)
        if trial.keypoint_jump_px is not None:
            jump_mask |= present & np.isfinite(trial.keypoint_jump_px) & (
                trial.keypoint_jump_px > cfg.max_jump_px
            )
        if t_len >= 2:
            diffs = np.linalg.norm(np.diff(raw_xy, axis=0), axis=-1)
            step_jump = np.isfinite(diffs) & (diffs > cfg.max_jump_px)
            jump_mask[1:] |= present[1:] & step_jump
        reasons[jump_mask] |= REASON_JUMP

    if cfg.edge_margin_px > 0 and width > 0 and height > 0:
        m = cfg.edge_margin_px
        x = raw_xy[..., 0]
        y = raw_xy[..., 1]
        edge_mask = present & (
            (x < m) | (x > (width - m)) | (y < m) | (y > (height - m))
        )
        reasons[edge_mask] |= REASON_EDGE_MARGIN

    valid_mask = reasons == 0
    clean_xy = raw_xy.copy()
    clean_xy[~valid_mask] = np.nan
    interpolated_mask = np.zeros((t_len, n_kp), dtype=bool)

    a_start, a_end = active_slice.start, active_slice.stop
    if a_end > a_start and cfg.max_gap_frames > 0:
        t_active = trial.timestamps_sec[a_start:a_end]
        for j in range(n_kp):
            kp_valid = valid_mask[a_start:a_end, j]
            runs = _find_false_runs(kp_valid)
            eligible = [r for r in runs if (r[1] - r[0]) <= cfg.max_gap_frames]
            if not eligible:
                continue

            obs_idx = np.flatnonzero(kp_valid)
            obs_t = t_active[obs_idx]
            use_cubic = cfg.interpolation == "cubic" and len(obs_idx) >= 4

            for coord in (0, 1):
                obs_v = clean_xy[a_start:a_end, j, coord][obs_idx]
                if use_cubic:
                    cs = CubicSpline(obs_t, obs_v, bc_type="not-a-knot")
                for rs, re in eligible:
                    gap_t = t_active[rs:re]
                    filled = cs(gap_t) if use_cubic else np.interp(gap_t, obs_t, obs_v)
                    clean_xy[a_start + rs : a_start + re, j, coord] = filled

            for rs, re in eligible:
                valid_mask[a_start + rs : a_start + re, j] = True
                interpolated_mask[a_start + rs : a_start + re, j] = True

    trial.clean_xy_px = clean_xy
    trial.valid_mask = valid_mask
    trial.interpolated_mask = interpolated_mask
    trial.outlier_reason = reasons
    trial.active_slice = active_slice
    return trial
