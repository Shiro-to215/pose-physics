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


def test_butterworth_exact_digital_warping_at_low_fps() -> None:
    fps = 60.0
    t_len = 360
    t = np.arange(t_len, dtype=np.float64) / fps
    # High cutoff relative to Nyquist (fc=15 Hz at fs=60 Hz -> fc/fs = 0.25)
    sig = np.sin(2.0 * np.pi * 15.0 * t)
    xy = np.zeros((t_len, 1, 2), dtype=np.float64)
    xy[:, 0, 0] = sig
    xy[:, 0, 1] = sig
    mask = np.ones((t_len, 1), dtype=bool)
    sl = slice(60, t_len - 60)
    amp_in = float(np.sqrt(np.mean(sig[sl] ** 2)))

    cfg = SmoothingConfig(
        method="butterworth", cutoff_hz=15.0, order=4, winter_correction=True
    )
    out = smooth_trajectory(xy, mask, fps, cfg)
    ratio = float(np.sqrt(np.mean(out[sl, 0, 0] ** 2))) / amp_in
    assert abs(ratio - (1.0 / np.sqrt(2.0))) < 0.03


def test_critically_damped_filter_gain_and_zero_step_overshoot() -> None:
    fps = 240.0
    t_len = 960
    t = np.arange(t_len, dtype=np.float64) / fps
    sig = np.sin(2.0 * np.pi * 10.0 * t)
    xy = np.zeros((t_len, 1, 2), dtype=np.float64)
    xy[:, 0, 0] = sig
    xy[:, 0, 1] = sig
    mask = np.ones((t_len, 1), dtype=bool)
    sl = slice(120, t_len - 120)
    amp_in = float(np.sqrt(np.mean(sig[sl] ** 2)))

    cfg_cd = SmoothingConfig(
        method="critically_damped", cutoff_hz=10.0, order=4, winter_correction=True
    )
    sm_cd = smooth_trajectory(xy, mask, fps, cfg_cd)
    ratio_cd = float(np.sqrt(np.mean(sm_cd[sl, 0, 0] ** 2))) / amp_in
    assert abs(ratio_cd - (1.0 / np.sqrt(2.0))) < 0.04

    # Step response: Critically Damped has zero overshoot; Butterworth overshoots
    step = np.zeros((480, 1, 2), dtype=np.float64)
    step[240:, 0, 0] = 1.0
    step[240:, 0, 1] = 1.0
    step_mask = np.ones((480, 1), dtype=bool)

    out_cd = smooth_trajectory(step, step_mask, fps, cfg_cd)
    cfg_bw = SmoothingConfig(method="butterworth", cutoff_hz=10.0, order=4, winter_correction=True)
    out_bw = smooth_trajectory(step, step_mask, fps, cfg_bw)

    assert float(np.max(out_cd[:, 0, 0])) <= 1.0001
    assert float(np.min(out_cd[:, 0, 0])) >= -0.0001
    assert float(np.max(out_bw[:, 0, 0])) > 1.025


def test_whittaker_3rd_order_preserves_parabola_and_bridges_missing_with_gcv_irls() -> None:
    fps = 240.0
    t_len = 240
    t = np.arange(t_len, dtype=np.float64) / fps
    # Ballistic flight parabola: constant acceleration -9.81 m/s^2
    parabola = 1.0 + 3.5 * t - 0.5 * 9.81 * (t ** 2)

    xy = np.zeros((t_len, 1, 2), dtype=np.float64)
    xy[:, 0, 0] = 7.0 * t
    xy[:, 0, 1] = parabola
    mask = np.ones((t_len, 1), dtype=bool)

    cfg_o3 = SmoothingConfig(
        method="weighted_whittaker",
        cutoff_hz=6.0,
        whittaker_order=3,
        whittaker_robust=False,
        whittaker_auto_gcv=False,
    )
    cfg_o2 = SmoothingConfig(
        method="weighted_whittaker",
        cutoff_hz=6.0,
        whittaker_order=2,
        whittaker_robust=False,
        whittaker_auto_gcv=False,
    )
    out_o3 = smooth_trajectory(xy, mask, fps, cfg_o3)
    out_o2 = smooth_trajectory(xy, mask, fps, cfg_o2)

    err_o3 = float(np.max(np.abs(out_o3[:, 0, 1] - parabola)))
    err_o2 = float(np.max(np.abs(out_o2[20:-20, 0, 1] - parabola[20:-20])))
    assert err_o3 < 1e-6
    assert err_o2 > 1e-3

    # Missing-data gap (w=0) along curved parabola + unflagged high-confidence spike (IRLS)
    xy_gap = xy.copy()
    interp_mask = np.zeros((t_len, 1), dtype=bool)
    # Put bad linear fill in gap [100:115]
    interp_mask[100:115, 0] = True
    xy_gap[100:115, 0, 1] = np.linspace(parabola[99], parabola[115], 17)[1:-1]
    # Unflagged spike at frame 60
    xy_gap[60, 0, 1] += 0.35

    cfg_rob = SmoothingConfig(
        method="weighted_whittaker",
        cutoff_hz=8.0,
        whittaker_order=3,
        whittaker_robust=True,
        whittaker_auto_gcv=False,
    )
    out_rob = smooth_trajectory(xy_gap, mask, fps, cfg_rob, interpolated_mask=interp_mask)
    assert abs(float(out_rob[60, 0, 1]) - float(parabola[60])) < 0.02
    assert float(np.max(np.abs(out_rob[100:115, 0, 1] - parabola[100:115]))) < 0.01

    # GCV automatic cutoff selection on noisy sine
    rng = np.random.default_rng(123)
    clean = np.sin(2.0 * np.pi * 2.5 * t)
    xy_noisy = np.zeros((t_len, 1, 2), dtype=np.float64)
    xy_noisy[:, 0, 0] = t
    xy_noisy[:, 0, 1] = clean + 0.015 * rng.normal(size=t_len)
    cfg_gcv = SmoothingConfig(
        method="weighted_whittaker",
        whittaker_order=3,
        whittaker_auto_gcv=True,
    )
    out_gcv = smooth_trajectory(xy_noisy, mask, fps, cfg_gcv)
    rmse = float(np.sqrt(np.mean((out_gcv[10:-10, 0, 1] - clean[10:-10]) ** 2)))
    assert rmse < 0.008


def test_rts_kalman_smoother_rejects_low_conf_spike_and_tracks_impact() -> None:
    fps = 240.0
    t_len = 240
    t = np.arange(t_len, dtype=np.float64) / fps
    # Piecewise velocity change (simulated touchdown impact at frame 120)
    clean_y = np.where(t < 0.5, 0.2 - 1.5 * (t - 0.5), 0.2 + 3.0 * (t - 0.5))
    rng = np.random.default_rng(9)
    xy = np.zeros((t_len, 1, 2), dtype=np.float64)
    xy[:, 0, 0] = 8.0 * t
    xy[:, 0, 1] = clean_y + 0.004 * rng.normal(size=t_len)
    # Low-confidence spike at frame 60
    xy[60, 0, 1] += 0.30
    scores = np.full((t_len, 1), 0.95)
    scores[60, 0] = 0.05
    mask = np.ones((t_len, 1), dtype=bool)

    cfg = SmoothingConfig(method="rts_kalman", cutoff_hz=12.0, kalman_adaptive=True)
    out = smooth_trajectory(xy, mask, fps, cfg, scores=scores)
    assert abs(float(out[60, 0, 1]) - float(clean_y[60])) < 0.03
    assert abs(float(out[120, 0, 1]) - float(clean_y[120])) < 0.025


def test_bone_length_regularization_reduces_shank_cv() -> None:
    fps = 240.0
    t_len = 200
    t = np.arange(t_len, dtype=np.float64) / fps
    rng = np.random.default_rng(55)
    xy = np.zeros((t_len, 17, 2), dtype=np.float64)
    # Fixed 0.40 m left thigh (11=hip, 13=knee) and 0.42 m left shank (13=knee, 15=ankle) + noise on ankle
    xy[:, 11, 0] = 2.0 * t
    xy[:, 11, 1] = 0.90
    xy[:, 13, 0] = 2.0 * t
    xy[:, 13, 1] = 0.50
    xy[:, 15, 0] = 2.0 * t + 0.08 * rng.normal(size=t_len)
    xy[:, 15, 1] = 0.08 + 0.08 * rng.normal(size=t_len)
    mask = np.ones((t_len, 17), dtype=bool)

    cfg_noreg = SmoothingConfig(method="none", bone_length_reg=False)
    cfg_reg = SmoothingConfig(method="none", bone_length_reg=True, bone_length_weight=0.8)
    # Apply regularization with a gentle smoother so bone_length_reg runs
    cfg_noreg_s = SmoothingConfig(method="butterworth", cutoff_hz=25.0, bone_length_reg=False)
    cfg_reg_s = SmoothingConfig(
        method="butterworth", cutoff_hz=25.0, bone_length_reg=True, bone_length_weight=0.8
    )
    out_noreg = smooth_trajectory(xy, mask, fps, cfg_noreg_s)
    out_reg = smooth_trajectory(xy, mask, fps, cfg_reg_s)
    _ = cfg_noreg, cfg_reg

    len_noreg = np.linalg.norm(out_noreg[:, 13] - out_noreg[:, 15], axis=1)
    len_reg = np.linalg.norm(out_reg[:, 13] - out_reg[:, 15], axis=1)
    cv_noreg = float(np.std(len_noreg) / np.mean(len_noreg))
    cv_reg = float(np.std(len_reg) / np.mean(len_reg))
    assert cv_reg < cv_noreg * 0.7


def test_upgraded_diagnostics_full_spectrum_challis_and_groups() -> None:
    fps = 240.0
    t_len = 480
    t = np.arange(t_len, dtype=np.float64) / fps
    rng = np.random.default_rng(77)
    xy = np.zeros((t_len, 17, 2), dtype=np.float64)
    # Trunk (11,12): 2 Hz; Knee (13,14): 5 Hz; Ankle (15,16): 10 Hz
    for idx in (11, 12):
        xy[:, idx, 0] = t * 4.0 + 0.003 * rng.normal(size=t_len)
        xy[:, idx, 1] = 0.9 + 0.12 * np.sin(2.0 * np.pi * 2.0 * t) + 0.003 * rng.normal(size=t_len)
    for idx in (13, 14):
        xy[:, idx, 0] = t * 4.0 + 0.004 * rng.normal(size=t_len)
        xy[:, idx, 1] = 0.5 + 0.15 * np.sin(2.0 * np.pi * 5.0 * t) + 0.004 * rng.normal(size=t_len)
    for idx in (15, 16):
        xy[:, idx, 0] = t * 4.0 + 0.005 * rng.normal(size=t_len)
        xy[:, idx, 1] = 0.1 + 0.10 * np.sin(2.0 * np.pi * 10.0 * t) + 0.005 * rng.normal(size=t_len)
    mask = np.ones((t_len, 17), dtype=bool)

    res = compute_winter_residual_analysis(
        xy, mask, fps, point_name="mid_hip", active_slice=slice(0, t_len)
    )
    assert max(res["cutoffs_hz"]) > 60.0
    assert res["recommended_hz_x"] is not None
    assert res["recommended_hz_y"] is not None
    assert res["challis_recommended_hz"] is not None
    assert "group_recommendations" in res
    assert set(res["group_recommendations"].keys()) == {"trunk", "mid", "distal"}
    json.dumps(res, allow_nan=False)


def test_long_jump_analysis_accepts_diff_method() -> None:
    from src.metrics.long_jump import compute_long_jump_analysis
    from src.models.config import LongJumpEvent, TrialAnnotations
    from src.models.trial import PoseTrial

    fps = 120.0
    n = 60
    t = np.arange(n, dtype=np.float64) / fps
    xy_m = np.zeros((n, 17, 2), dtype=np.float64)
    xy_m[:, 11, 0] = 7.0 * t
    xy_m[:, 12, 0] = 7.0 * t
    xy_m[:, 11, 1] = 0.9 + 0.2 * t
    xy_m[:, 12, 1] = 0.9 + 0.2 * t

    trial = PoseTrial(
        trial_id="t1",
        camera_id="c1",
        session_id="s1",
        pose_dir=Path("."),
        fps=fps,
        image_size=(1920, 1080),
        raw_xy_px=xy_m.copy(),
        scores=np.ones((n, 17), dtype=np.float64),
        timestamps_sec=t,
        time_axis_sec=t,
        valid_mask=np.ones((n, 17), dtype=bool),
        interpolated_mask=np.zeros((n, 17), dtype=bool),
        norm_xy_m=xy_m.copy(),
        smooth_xy_m=xy_m.copy(),
    )
    ann = TrialAnnotations(
        camera_role="takeoff",
        events=[
            LongJumpEvent(key="td", label="TD", frame=15),
            LongJumpEvent(key="to", label="TO", frame=35),
        ],
    )
    out = compute_long_jump_analysis(trial, {}, ann, diff_method="savgol", window_ms=45.0)
    assert out["takeoff_summary"]["vx_to_mps"] is not None
    assert abs(out["takeoff_summary"]["vx_to_mps"] - 7.0) < 0.2
