from __future__ import annotations

from pathlib import Path

import numpy as np

from src.core.preprocess import preprocess_trial
from src.core.smoothing import smooth_trajectory
from src.metrics.registry import execute_metrics
from src.models.config import MetricSpec, PreprocessConfig, SmoothingConfig
from src.models.trial import PoseTrial


def _make_empty_trial(t_len: int, fps: float, image_size=(1920, 1080)) -> PoseTrial:
    ts = np.arange(t_len, dtype=np.float64) / fps
    return PoseTrial(
        trial_id="syn_1",
        camera_id="syn_cam",
        session_id="syn_sess",
        pose_dir=Path("."),
        timestamps_sec=ts,
        time_axis_sec=ts.copy(),
        fps=fps,
        image_size=image_size,
        raw_xy_px=np.full((t_len, 17, 2), np.nan, dtype=np.float64),
        scores=np.ones((t_len, 17), dtype=np.float64),
    )


def test_constant_acceleration_velocity() -> None:
    fps = 120.0
    t_len = 120
    trial = _make_empty_trial(t_len, fps)
    t = trial.timestamps_sec

    v0 = 2.5
    acc = 4.0
    vy_const = 0.75

    x = v0 * t + 0.5 * acc * (t ** 2)
    y = 1.0 + vy_const * t

    xy_m = np.full((t_len, 17, 2), np.nan, dtype=np.float64)
    xy_m[:, 11, 0] = x
    xy_m[:, 11, 1] = y
    xy_m[:, 12, 0] = x
    xy_m[:, 12, 1] = y

    trial.valid_mask = np.zeros((t_len, 17), dtype=bool)
    trial.valid_mask[:, 11] = True
    trial.valid_mask[:, 12] = True
    trial.interpolated_mask = np.zeros((t_len, 17), dtype=bool)
    trial.active_slice = slice(0, t_len)
    trial.norm_xy_m = xy_m.copy()
    trial.smooth_xy_m = xy_m.copy()

    specs = [
        MetricSpec(
            id="vel_central",
            metric_type="point_velocity",
            label="腰中点(中心差分)",
            params={"point": "mid_hip", "components": ["vx", "vy", "speed"], "diff_method": "central"},
        ),
        MetricSpec(
            id="vel_sg",
            metric_type="point_velocity",
            label="腰中点(SG)",
            params={"point": "mid_hip", "components": ["vx", "vy"], "diff_method": "savgol"},
        ),
    ]
    res = execute_metrics(trial, specs)

    expected_vx = v0 + acc * t
    inner = slice(5, t_len - 5)

    vx_c = res["vel_central"].series[0].values[inner]
    vy_c = res["vel_central"].series[1].values[inner]
    assert np.allclose(vx_c, expected_vx[inner], atol=1e-6)
    assert np.allclose(vy_c, vy_const, atol=1e-6)

    vx_sg = res["vel_sg"].series[0].values[inner]
    assert np.allclose(vx_sg, expected_vx[inner], atol=1e-4)


def test_three_point_angles_exact() -> None:
    trial = _make_empty_trial(5, 100.0)
    xy_m = np.zeros((5, 17, 2), dtype=np.float64)
    # Vertex b = left_knee (idx 13) at (0, 0)
    # Point a = left_hip (idx 11), Point c = left_ankle (idx 15)
    # Frame 0: 90 deg
    xy_m[0, 11] = [0.0, 1.0]
    xy_m[0, 13] = [0.0, 0.0]
    xy_m[0, 15] = [1.0, 0.0]
    # Frame 1: 120 deg
    xy_m[1, 11] = [0.0, 1.0]
    xy_m[1, 13] = [0.0, 0.0]
    xy_m[1, 15] = [np.sin(np.radians(120.0)), np.cos(np.radians(120.0))]
    # Frame 2: 180 deg
    xy_m[2, 11] = [0.0, 1.0]
    xy_m[2, 13] = [0.0, 0.0]
    xy_m[2, 15] = [0.0, -1.0]
    # Frame 3: +45 deg from vertical (mid_hip -> mid_shoulder leaning +X)
    xy_m[3, 5] = [1.0, 1.0]
    xy_m[3, 6] = [1.0, 1.0]
    xy_m[3, 11] = [0.0, 0.0]
    xy_m[3, 12] = [0.0, 0.0]
    # Frame 4: -45 deg from vertical (leaning -X)
    xy_m[4, 5] = [-1.0, 1.0]
    xy_m[4, 6] = [-1.0, 1.0]
    xy_m[4, 11] = [0.0, 0.0]
    xy_m[4, 12] = [0.0, 0.0]

    trial.valid_mask = np.ones((5, 17), dtype=bool)
    trial.interpolated_mask = np.zeros((5, 17), dtype=bool)
    trial.active_slice = slice(0, 5)
    trial.norm_xy_m = xy_m.copy()
    trial.smooth_xy_m = xy_m.copy()

    specs = [
        MetricSpec(
            id="ang_int",
            metric_type="three_point_angle",
            label="内角",
            params={"a": "left_hip", "b": "left_knee", "c": "left_ankle", "mode": "interior"},
        ),
        MetricSpec(
            id="ang_flex",
            metric_type="three_point_angle",
            label="屈曲角",
            params={"a": "left_hip", "b": "left_knee", "c": "left_ankle", "mode": "flexion"},
        ),
        MetricSpec(
            id="ang_trunk",
            metric_type="three_point_angle",
            label="体幹角",
            params={"a": "mid_shoulder", "b": "mid_hip", "c": "vertical", "mode": "signed"},
        ),
    ]
    res = execute_metrics(trial, specs)

    ang_int = res["ang_int"].series[0].values
    assert np.allclose(ang_int[:3], [90.0, 120.0, 180.0], atol=1e-6)

    ang_flex = res["ang_flex"].series[0].values
    assert np.allclose(ang_flex[:3], [90.0, 60.0, 0.0], atol=1e-6)

    ang_trunk = res["ang_trunk"].series[0].values
    assert np.allclose(ang_trunk[3:5], [45.0, -45.0], atol=1e-6)


def test_butterworth_zero_phase_sine() -> None:
    fps = 240.0
    t_len = 480
    t = np.arange(t_len, dtype=np.float64) / fps
    clean = np.sin(2.0 * np.pi * 2.0 * t)
    noise = 0.25 * np.sin(2.0 * np.pi * 50.0 * t)

    xy = np.zeros((t_len, 1, 2), dtype=np.float64)
    xy[:, 0, 0] = clean + noise
    xy[:, 0, 1] = clean
    mask = np.ones((t_len, 1), dtype=bool)

    cfg = SmoothingConfig(method="butterworth", cutoff_hz=10.0, order=4)
    sm = smooth_trajectory(xy, mask, fps, cfg)

    # Check interior (away from boundary transient) has zero phase lag & suppressed 50 Hz noise
    sl = slice(40, t_len - 40)
    err = np.max(np.abs(sm[sl, 0, 0] - clean[sl]))
    assert err < 0.02

    corr = np.correlate(sm[sl, 0, 0], clean[sl], mode="full")
    lag = int(np.argmax(corr)) - (len(clean[sl]) - 1)
    assert lag == 0


def test_preprocess_gap_interpolation_and_boundaries() -> None:
    trial = _make_empty_trial(30, 100.0)
    # Frames 0..4 leading missing, 25..29 trailing missing
    for f in range(5, 25):
        trial.raw_xy_px[f, 0] = [100.0 + f * 5.0, 500.0]
        trial.raw_xy_px[f, 1] = [100.0 + f * 5.0, 520.0]

    # Small interior gap of 3 frames (10, 11, 12) on keypoint 0
    for f in (10, 11, 12):
        trial.scores[f, 0] = 0.1  # below 0.45

    # Large interior gap of 8 frames (10..17) on keypoint 1 (> max_gap=4)
    for f in range(10, 18):
        trial.scores[f, 1] = 0.1

    cfg = PreprocessConfig(min_score=0.45, max_gap_frames=4, edge_margin_px=10.0)
    out = preprocess_trial(trial, cfg)

    assert out.active_slice == slice(5, 25)
    # Leading/trailing stay invalid & NaN
    assert not np.any(out.valid_mask[:5, :])
    assert not np.any(out.valid_mask[25:, :])
    # KP 0 gap filled accurately by linear interpolation
    assert np.all(out.valid_mask[10:13, 0])
    assert np.all(out.interpolated_mask[10:13, 0])
    assert np.allclose(out.clean_xy_px[10:13, 0, 0], [150.0, 155.0, 160.0], atol=1e-6)
    # KP 1 large gap NOT filled
    assert not np.any(out.valid_mask[10:18, 1])
    assert not np.any(out.interpolated_mask[10:18, 1])
