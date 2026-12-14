from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from src.bridge.api import WorkbenchBridge
from src.core.smoothing import (
    _weighted_whittaker_1d_run,
    compute_winter_residual_analysis,
    smooth_trajectory,
)
from src.models.config import SmoothingConfig


def test_butterworth_effective_order_and_winter_correction() -> None:
    fps = 240.0
    t_len = 960
    t = np.arange(t_len, dtype=np.float64) / fps
    # Pure tone right at fc = 10 Hz
    sig = np.sin(2.0 * np.pi * 10.0 * t)
    xy = np.zeros((t_len, 1, 2), dtype=np.float64)
    xy[:, 0, 0] = sig
    xy[:, 0, 1] = sig
    mask = np.ones((t_len, 1), dtype=bool)

    sl = slice(120, t_len - 120)
    amp_in = float(np.sqrt(np.mean(sig[sl] ** 2)))

    cfg_corr = SmoothingConfig(
        method="butterworth", cutoff_hz=10.0, order=4, winter_correction=True
    )
    sm_corr = smooth_trajectory(xy, mask, fps, cfg_corr)
    ratio_corr = float(np.sqrt(np.mean(sm_corr[sl, 0, 0] ** 2))) / amp_in
    # With Winter dual-pass correction, gain at fc is -3 dB (~0.707)
    assert abs(ratio_corr - (1.0 / np.sqrt(2.0))) < 0.04

    cfg_nocorr = SmoothingConfig(
        method="butterworth", cutoff_hz=10.0, order=4, winter_correction=False
    )
    sm_nocorr = smooth_trajectory(xy, mask, fps, cfg_nocorr)
    ratio_nocorr = float(np.sqrt(np.mean(sm_nocorr[sl, 0, 0] ** 2))) / amp_in
    # Without Winter correction, dual-pass gain at fc is -6 dB (~0.5)
    assert abs(ratio_nocorr - 0.5) < 0.04


def test_hampel_spike_filter_preserves_sine_and_removes_spike() -> None:
    fps = 240.0
    t_len = 240
    t = np.arange(t_len, dtype=np.float64) / fps
    clean = np.sin(2.0 * np.pi * 2.0 * t)
    xy = np.zeros((t_len, 1, 2), dtype=np.float64)
    xy[:, 0, 0] = clean
    xy[:, 0, 1] = clean + 0.002 * np.cos(2.0 * np.pi * 15.0 * t)
    # Inject isolated 1-frame spike
    xy[100, 0, 1] += 0.35
    mask = np.ones((t_len, 1), dtype=bool)

    cfg = SmoothingConfig(
        method="none",
        hampel_enabled=True,
        hampel_window_ms=35.0,
        hampel_n_sigma=3.0,
    )
    out = smooth_trajectory(xy, mask, fps, cfg)
    assert abs(out[100, 0, 1] - clean[100]) < 0.02
    # Non-spike sine values are left untouched
    assert np.max(np.abs(out[20:80, 0, 0] - clean[20:80])) < 1e-9


def test_weighted_whittaker_banded_matches_dense_and_downweights_low_score() -> None:
    rng = np.random.default_rng(42)
    n = 120
    fps = 120.0
    t = np.arange(n, dtype=np.float64) / fps
    y = np.sin(2.0 * np.pi * 1.5 * t) + 0.02 * rng.normal(size=n)
    w = np.ones(n, dtype=np.float64)
    w[50] = 0.01

    # Compare fast solve_banded against explicit dense normal equation
    fc = 8.0
    lam = (2.0 * np.sin(np.pi * fc / fps)) ** -4.0
    D = np.diff(np.eye(n), n=2, axis=0)
    z_dense = np.linalg.solve(np.diag(w) + lam * (D.T @ D), w * y)
    z_banded = _weighted_whittaker_1d_run(y, w, fps, fc)
    assert np.allclose(z_banded, z_dense, atol=1e-9)

    # Now inject a large outlier at frame 60 with very low confidence score (0.05)
    xy = np.zeros((n, 1, 2), dtype=np.float64)
    xy[:, 0, 0] = t
    xy[:, 0, 1] = np.sin(2.0 * np.pi * 1.5 * t)
    clean_y60 = float(xy[60, 0, 1])
    xy[60, 0, 1] += 0.40

    mask = np.ones((n, 1), dtype=bool)
    scores_hi = np.full((n, 1), 0.95)
    scores_lo = np.full((n, 1), 0.95)
    scores_lo[60, 0] = 0.05

    cfg = SmoothingConfig(method="weighted_whittaker", cutoff_hz=8.0)
    out_hi = smooth_trajectory(xy, mask, fps, cfg, scores=scores_hi)
    out_lo = smooth_trajectory(xy, mask, fps, cfg, scores=scores_lo)

    err_hi = abs(out_hi[60, 0, 1] - clean_y60)
    err_lo = abs(out_lo[60, 0, 1] - clean_y60)
    assert err_lo < err_hi * 0.25


def test_body_group_cutoffs_differentiate_trunk_and_distal() -> None:
    fps = 240.0
    t_len = 480
    t = np.arange(t_len, dtype=np.float64) / fps
    # 12 Hz oscillation on both left_hip (idx 11, trunk) and left_ankle (idx 15, distal)
    sig = np.sin(2.0 * np.pi * 12.0 * t)
    xy = np.zeros((t_len, 17, 2), dtype=np.float64)
    xy[:, 11, 1] = sig
    xy[:, 15, 1] = sig
    mask = np.ones((t_len, 17), dtype=bool)

    cfg = SmoothingConfig(
        method="butterworth",
        order=4,
        winter_correction=True,
        use_body_group_cutoffs=True,
        group_cutoffs_hz={"trunk": 4.0, "mid": 10.0, "distal": 25.0},
    )
    out = smooth_trajectory(xy, mask, fps, cfg)
    sl = slice(80, t_len - 80)
    hip_amp = float(np.std(out[sl, 11, 1]))
    ankle_amp = float(np.std(out[sl, 15, 1]))
    assert hip_amp < 0.05
    assert ankle_amp > 0.65


def test_winter_residual_analysis_and_bridge_target_point(tmp_path: Path) -> None:
    from tests.test_phase1_api import _create_synthetic_norm_npz, _create_synthetic_video

    fps = 240.0
    t_len = 480
    t = np.arange(t_len, dtype=np.float64) / fps
    rng = np.random.default_rng(7)
    xy = np.zeros((t_len, 17, 2), dtype=np.float64)
    xy[:, 11, 0] = t * 2.0 + 0.004 * rng.normal(size=t_len)
    xy[:, 11, 1] = 0.9 + 0.15 * np.sin(2.0 * np.pi * 2.0 * t) + 0.004 * rng.normal(size=t_len)
    xy[:, 12] = xy[:, 11]
    mask = np.ones((t_len, 17), dtype=bool)

    res = compute_winter_residual_analysis(
        xy, mask, fps, point_name="mid_hip", active_slice=slice(0, t_len)
    )
    assert len(res["cutoffs_hz"]) >= 10
    assert res["rms_total_mm"][0] > res["rms_total_mm"][-1]
    assert res["recommended_hz"] is not None

    # End-to-end bridge test with target_point="left_ankle" and preset persistence
    cam = tmp_path / "camC"
    v1 = _create_synthetic_video(cam / "1", fps=120.0, n_frames=80)
    norm_path = _create_synthetic_norm_npz(tmp_path / "camera_norm.npz")
    shutil.copytree(Path(__file__).resolve().parents[1] / "config", tmp_path / "config")

    bridge = WorkbenchBridge(project_root=tmp_path)
    cfg = bridge.get_default_config()
    cfg["smoothing"]["method"] = "weighted_whittaker"
    cfg["smoothing"]["hampel_enabled"] = True
    cfg["smoothing"]["use_body_group_cutoffs"] = True

    preview = bridge.preview_smoothing(str(v1), str(norm_path), cfg, target_point="left_ankle")
    encoded = json.dumps(preview, allow_nan=False, ensure_ascii=False)
    assert len(encoded) > 500
    assert preview["target_point"] == "left_ankle"
    assert preview["target_label_ja"] == "左足首"
    assert "metrics" in preview["primary"]
    assert "residual_analysis" in preview

    bridge.save_smoothing_preset(
        "p2_preset",
        {
            "smoothing": cfg["smoothing"],
            "show_raw": True,
            "comparison_filters": [],
        },
    )
    loaded = bridge.load_smoothing_preset("p2_preset")
    assert loaded["smoothing"]["method"] == "weighted_whittaker"
    assert loaded["smoothing"]["hampel_enabled"] is True
    assert loaded["smoothing"]["use_body_group_cutoffs"] is True
