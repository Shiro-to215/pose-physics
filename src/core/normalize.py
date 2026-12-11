from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.io.pose_loader import COCO17_NAMES
from src.models.config import NormalizeConfig
from src.models.trial import (
    REASON_EDGE_MARGIN,
    REASON_JUMP,
    NormalizationModel,
    PoseTrial,
    QualityReport,
    SegmentQc,
)

KP_INDEX = {name: i for i, name in enumerate(COCO17_NAMES)}


def _load_qc_segments() -> list[dict[str, Any]]:
    cfg_path = Path(__file__).resolve().parents[2] / "config" / "skeleton_coco17.json"
    if cfg_path.exists():
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return list(data.get("qc_segments", []))
    return []


def _resolve_point_series(xy_m: np.ndarray, valid_mask: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    if name in KP_INDEX:
        idx = KP_INDEX[name]
        return xy_m[:, idx, :], valid_mask[:, idx]
    if name == "mid_hip":
        return 0.5 * (xy_m[:, 11, :] + xy_m[:, 12, :]), valid_mask[:, 11] & valid_mask[:, 12]
    if name == "mid_shoulder":
        return 0.5 * (xy_m[:, 5, :] + xy_m[:, 6, :]), valid_mask[:, 5] & valid_mask[:, 6]
    if name == "mid_ankle":
        return 0.5 * (xy_m[:, 15, :] + xy_m[:, 16, :]), valid_mask[:, 15] & valid_mask[:, 16]
    raise KeyError(f"Unknown point name in QC segment definition: {name}")


def _compute_time_axis(trial: PoseTrial, cfg: NormalizeConfig) -> np.ndarray:
    ts = trial.timestamps_sec
    if len(ts) == 0:
        return ts.copy()
    if cfg.time_zero_mode == "detection_start" and trial.active_slice.stop > trial.active_slice.start:
        t0 = ts[trial.active_slice.start]
    elif cfg.time_zero_mode == "custom_frame":
        idx = int(np.clip(cfg.time_zero_frame, 0, len(ts) - 1))
        t0 = ts[idx]
    else:
        t0 = ts[0]
    return ts - t0


def _compute_qc(
    trial: PoseTrial,
    norm: NormalizationModel,
    w_min: float | None,
    w_max: float | None,
    x_flipped: bool,
    ground_y_offset: float,
) -> QualityReport:
    a_start, a_end = trial.active_slice.start, trial.active_slice.stop
    active_count = max(0, a_end - a_start)
    total_frames = trial.raw_xy_px.shape[0]

    if active_count > 0:
        active_valid = trial.valid_mask[a_start:a_end]
        active_interp = trial.interpolated_mask[a_start:a_end]
        total_valid_kp = int(active_valid.sum())
        interp_ratio = (
            100.0 * float(active_interp.sum()) / float(total_valid_kp)
            if total_valid_kp > 0
            else 0.0
        )
        jump_cnt = int(((trial.outlier_reason[a_start:a_end] & REASON_JUMP) != 0).sum())
        edge_cnt = int(((trial.outlier_reason[a_start:a_end] & REASON_EDGE_MARGIN) != 0).sum())
    else:
        interp_ratio = 0.0
        jump_cnt = 0
        edge_cnt = 0

    segments: list[SegmentQc] = []
    warnings: list[str] = []
    non_interp_valid = trial.valid_mask & (~trial.interpolated_mask)

    for seg in _load_qc_segments():
        pa, va = _resolve_point_series(trial.norm_xy_m, non_interp_valid, seg["a"])
        pb, vb = _resolve_point_series(trial.norm_xy_m, non_interp_valid, seg["b"])
        both = va & vb
        if a_end > a_start:
            sl_mask = np.zeros(total_frames, dtype=bool)
            sl_mask[a_start:a_end] = True
            both &= sl_mask
        idx = np.flatnonzero(both)
        if len(idx) >= 3:
            lengths = np.linalg.norm(pa[idx] - pb[idx], axis=-1)
            med = float(np.median(lengths))
            mean = float(np.mean(lengths))
            cv = 100.0 * float(np.std(lengths)) / mean if mean > 1e-6 else None
            n = len(lengths)
            t1, t2 = n // 3, (2 * n) // 3
            early_m = float(np.median(lengths[:t1])) if t1 > 0 else med
            mid_m = float(np.median(lengths[t1:t2])) if t2 > t1 else med
            late_m = float(np.median(lengths[t2:])) if n > t2 else med
        else:
            med, cv, early_m, mid_m, late_m = None, None, None, None, None

        segments.append(
            SegmentQc(
                name=str(seg["name"]),
                label_ja=str(seg.get("label_ja", seg["name"])),
                median_m=med,
                cv_pct=cv,
                early_m=early_m,
                mid_m=mid_m,
                late_m=late_m,
            )
        )

    if interp_ratio > 10.0:
        warnings.append(f"補間率が {interp_ratio:.1f}% と高めです")
    for s in segments:
        if s.cv_pct is not None and s.cv_pct > 10.0 and "shank" in s.name:
            warnings.append(f"{s.label_ja}長の変動係数 (CV={s.cv_pct:.1f}%) が大きめです")
    if w_min is not None and w_min <= 0.1:
        warnings.append(f"ホモグラフィ射影分母 w の最小値が過小 ({w_min:.3f}) です")
    if active_count == 0:
        warnings.append("有効な骨格フレームが検出されていません")

    status = "ok"
    if active_count == 0 or (w_min is not None and w_min <= 0.0):
        status = "error"
    elif warnings:
        status = "warn"

    return QualityReport(
        resolution_match=(trial.image_size == norm.image_size),
        pose_image_size=trial.image_size,
        norm_image_size=norm.image_size,
        total_frames=total_frames,
        active_start_frame=a_start,
        active_end_frame=a_end,
        active_frame_count=active_count,
        interpolation_ratio_pct=interp_ratio,
        jump_outlier_count=jump_cnt,
        edge_excluded_count=edge_cnt,
        projective_w_min=w_min,
        projective_w_max=w_max,
        x_flipped=x_flipped,
        ground_y_offset_m=ground_y_offset,
        segments=segments,
        status=status,
        warnings=warnings,
    )


def normalize_trial(
    trial: PoseTrial,
    norm: NormalizationModel,
    cfg: NormalizeConfig,
) -> PoseTrial:
    """Apply lens undistortion, 2D homography, coordinate/time normalization, and QC."""
    if trial.image_size != norm.image_size:
        pw, ph = trial.image_size
        nw, nh = norm.image_size
        raise ValueError(
            f"解像度不一致: 骨格動画は {pw}×{ph} ですが、正規化ファイルは {nw}×{nh} です。"
            "同じカメラの正規化ファイルを選択してください。"
        )

    src_xy = trial.clean_xy_px if trial.clean_xy_px.size else trial.raw_xy_px
    t_len, n_kp, _ = src_xy.shape
    flat = src_xy.reshape(-1, 1, 2).astype(np.float64)
    finite_mask = np.isfinite(flat[:, 0, 0]) & np.isfinite(flat[:, 0, 1])

    norm_flat = np.full((t_len * n_kp, 2), np.nan, dtype=np.float64)
    w_min: float | None = None
    w_max: float | None = None

    if np.any(finite_mask):
        pts = flat[finite_mask]
        if cfg.use_undistort:
            pts = cv2.undistortPoints(
                pts,
                norm.camera_matrix,
                norm.distortion_coefficients,
                P=norm.undistort_camera_matrix,
            )
        px = pts[:, 0, 0]
        py = pts[:, 0, 1]
        H = norm.homography_matrix
        w = H[2, 0] * px + H[2, 1] * py + H[2, 2]
        wx = (H[0, 0] * px + H[0, 1] * py + H[0, 2]) / w
        wy = (H[1, 0] * px + H[1, 1] * py + H[1, 2]) / w
        norm_flat[finite_mask, 0] = wx
        norm_flat[finite_mask, 1] = wy
        w_min = float(np.min(w))
        w_max = float(np.max(w))

    norm_xy_m = norm_flat.reshape(t_len, n_kp, 2)

    # Unify forward travel direction to +X if requested
    x_flipped = False
    a_start, a_end = trial.active_slice.start, trial.active_slice.stop
    if cfg.auto_flip_x_forward and a_end > a_start:
        hip_valid = trial.valid_mask[a_start:a_end, 11] & trial.valid_mask[a_start:a_end, 12]
        hip_idx = np.flatnonzero(hip_valid)
        if len(hip_idx) >= 2:
            mid_hip_x = 0.5 * (
                norm_xy_m[a_start + hip_idx, 11, 0] + norm_xy_m[a_start + hip_idx, 12, 0]
            )
            if float(mid_hip_x[-1] - mid_hip_x[0]) < 0.0:
                norm_xy_m[..., 0] = -norm_xy_m[..., 0]
                x_flipped = True

    # Ground Y=0 offset
    ground_y_offset = 0.0
    if cfg.ground_y_mode == "auto_ankle_p5" and a_end > a_start:
        non_interp = trial.valid_mask[a_start:a_end] & (~trial.interpolated_mask[a_start:a_end])
        ankle_vals: list[np.ndarray] = []
        for idx_kp in (15, 16):
            ok = non_interp[:, idx_kp] & np.isfinite(norm_xy_m[a_start:a_end, idx_kp, 1])
            if np.any(ok):
                ankle_vals.append(norm_xy_m[a_start:a_end, idx_kp, 1][ok])
        if ankle_vals:
            ground_y_offset = float(np.percentile(np.concatenate(ankle_vals), 5.0))
    elif cfg.ground_y_mode == "manual":
        ground_y_offset = float(cfg.manual_ground_y_m)

    if ground_y_offset != 0.0:
        norm_xy_m[..., 1] = norm_xy_m[..., 1] - ground_y_offset

    trial.norm_xy_m = norm_xy_m
    trial.time_axis_sec = _compute_time_axis(trial, cfg)
    trial.qc = _compute_qc(trial, norm, w_min, w_max, x_flipped, ground_y_offset)
    return trial
