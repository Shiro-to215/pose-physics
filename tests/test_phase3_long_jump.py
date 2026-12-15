from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.bridge.api import WorkbenchBridge
from src.core.pipeline import AnalysisPipeline
from src.io.exporter import export_trial_outputs
from src.metrics.long_jump import (
    compute_long_jump_analysis,
    detect_long_jump_annotations,
    infer_camera_role,
)
from src.metrics.registry import execute_metrics
from src.models.config import LongJumpEvent, PipelineConfig, StepContact, TrialAnnotations
from src.models.trial import PoseTrial


def _make_trial(t_len: int, fps: float, xy_m: np.ndarray, camera_id: str) -> PoseTrial:
    ts = np.arange(t_len, dtype=np.float64) / fps
    return PoseTrial(
        trial_id="1",
        camera_id=camera_id,
        session_id="test_sess",
        pose_dir=Path(f"/{camera_id}/1"),
        timestamps_sec=ts,
        time_axis_sec=ts.copy(),
        fps=fps,
        image_size=(1280, 720),
        raw_xy_px=np.zeros((t_len, 17, 2), dtype=np.float64),
        scores=np.ones((t_len, 17), dtype=np.float64),
        valid_mask=np.ones((t_len, 17), dtype=bool),
        interpolated_mask=np.zeros((t_len, 17), dtype=bool),
        active_slice=slice(0, t_len),
        norm_xy_m=xy_m.copy(),
        smooth_xy_m=xy_m.copy(),
    )


def test_infer_camera_role() -> None:
    assert infer_camera_role("助走-GoPro", "/data/助走/1") == "approach"
    assert infer_camera_role("踏切左-SONY", "/data/踏切/1") == "takeoff"
    assert infer_camera_role("空中動作-GoPro", "/data/空中/1") == "flight"


def test_approach_step_detection_ankle_y_and_zeni() -> None:
    fps = 120.0
    t_len = 160
    t = np.arange(t_len, dtype=np.float64) / fps
    xy = np.zeros((t_len, 17, 2), dtype=np.float64)

    # Constant 7.5 m/s forward run, 2 Hz stride cycle (4 steps/sec)
    hip_x = 7.5 * t
    xy[:, 11, 0] = hip_x
    xy[:, 12, 0] = hip_x
    xy[:, 11, 1] = 0.95
    xy[:, 12, 1] = 0.95
    xy[:, 5, 0] = hip_x
    xy[:, 6, 0] = hip_x
    xy[:, 5, 1] = 1.45
    xy[:, 6, 1] = 1.45

    # Left foot contacts at phase 0.25*pi? Let cos = -1 -> y min when 2*pi*2*t = pi*(2k+1) => t=0.25, 0.75, 1.25 (frames 30, 90, 150? Wait: t=0.125->15, 0.625->75, 1.125->135)
    # Right foot 180 deg out of phase => contacts at t=0.375->45, 0.875->105
    phase_l = 2.0 * np.pi * 2.0 * (t - 0.125)
    phase_r = 2.0 * np.pi * 2.0 * (t - 0.375)
    xy[:, 15, 1] = 0.22 - 0.18 * np.cos(phase_l)
    xy[:, 16, 1] = 0.22 - 0.18 * np.cos(phase_r)
    # Zeni relative X peaks at contact (phase = 0)
    xy[:, 15, 0] = hip_x + 0.40 * np.cos(phase_l)
    xy[:, 16, 0] = hip_x + 0.40 * np.cos(phase_r)

    trial = _make_trial(t_len, fps, xy, "助走-GoPro")

    ann_y = detect_long_jump_annotations(trial, "approach", step_method="ankle_y_min")
    ann_z = detect_long_jump_annotations(trial, "approach", step_method="zeni")

    assert len(ann_y.steps) >= 4
    assert len(ann_z.steps) >= 4
    assert [s.frame for s in ann_y.steps[:4]] == [15, 45, 75, 105]
    assert [s.foot for s in ann_y.steps[:4]] == ["L", "R", "L", "R"]
    assert [s.frame for s in ann_z.steps[:4]] == [15, 45, 75, 105]

    cfg = PipelineConfig.load_default()
    metrics = execute_metrics(trial, cfg.metrics)
    lj = compute_long_jump_analysis(trial, metrics, ann_y)
    assert lj["approach_summary"]["step_count"] == len(ann_y.steps) - 1
    assert abs(lj["approach_summary"]["peak_step_vx_mps"] - 7.5) < 0.2
    assert abs(lj["approach_summary"]["mean_step_length_m"] - 1.875) < 0.08


def test_takeoff_and_flight_detection_and_metrics() -> None:
    fps = 240.0
    t_len = 120
    t = np.arange(t_len, dtype=np.float64) / fps

    # Takeoff synthetic trial: TD around frame 40, TO around frame 70
    xy_to = np.zeros((t_len, 17, 2), dtype=np.float64)
    vx = np.where(t < 40 / fps, 8.2, np.where(t < 70 / fps, 7.6, 7.6))
    hip_x = np.cumsum(vx) / fps
    hip_y = np.where(
        t < 40 / fps,
        0.92,
        np.where(t < 70 / fps, 0.92 + 0.5 * 22.0 * (t - 40 / fps) ** 2, 0.92 + 0.5 * 22.0 * (30 / fps) ** 2 + 2.75 * (t - 70 / fps)),
    )
    xy_to[:, 11, 0] = hip_x
    xy_to[:, 12, 0] = hip_x
    xy_to[:, 11, 1] = hip_y
    xy_to[:, 12, 1] = hip_y
    xy_to[:, 5, 0] = hip_x + 0.05
    xy_to[:, 6, 0] = hip_x + 0.05
    xy_to[:, 5, 1] = hip_y + 0.5
    xy_to[:, 6, 1] = hip_y + 0.5
    # Left ankle is takeoff foot: low 0.04 m from frame 38..68, lifts off after 68
    la_y = np.where(t < 38 / fps, 0.25 - 5.0 * (t - 20 / fps) ** 2, np.where(t <= 68 / fps, 0.04, 0.04 + 4.0 * (t - 68 / fps)))
    la_y = np.clip(la_y, 0.04, 1.2)
    xy_to[:, 15, 0] = hip_x
    xy_to[:, 15, 1] = la_y
    xy_to[:, 13, 0] = hip_x + 0.08
    xy_to[:, 13, 1] = 0.5 * (hip_y + la_y)
    # Right ankle higher (swing leg)
    xy_to[:, 16, 0] = hip_x + 0.15
    xy_to[:, 16, 1] = 0.35
    xy_to[:, 14, 0] = hip_x + 0.25
    xy_to[:, 14, 1] = 0.70

    trial_to = _make_trial(t_len, fps, xy_to, "踏切左-SONY")
    ann_to = detect_long_jump_annotations(trial_to, "takeoff")
    ev_keys = {e.key: e.frame for e in ann_to.events}
    assert "td" in ev_keys and "to" in ev_keys
    assert ev_keys["to"] > ev_keys["td"]

    cfg = PipelineConfig.load_default()
    metrics_to = execute_metrics(trial_to, cfg.metrics)
    lj_to = compute_long_jump_analysis(trial_to, metrics_to, ann_to)
    assert lj_to["takeoff_summary"]["contact_time_ms"] > 20.0
    assert lj_to["takeoff_summary"]["takeoff_angle_deg"] > 5.0
    assert len(lj_to["event_snapshots"]) >= 2

    # Flight synthetic trial: apex at frame 55, landing at frame 100
    xy_fl = np.zeros((t_len, 17, 2), dtype=np.float64)
    xy_fl[:, 11, 0] = 7.5 * t
    xy_fl[:, 12, 0] = 7.5 * t
    apex_t = 55.0 / fps
    hy = 1.65 - 4.9 * (t - apex_t) ** 2
    xy_fl[:, 11, 1] = hy
    xy_fl[:, 12, 1] = hy
    xy_fl[:, 5, 0] = 7.5 * t + 0.06
    xy_fl[:, 6, 0] = 7.5 * t + 0.06
    xy_fl[:, 5, 1] = hy + 0.45
    xy_fl[:, 6, 1] = hy + 0.45
    # Ankles drop down toward sand at f=100 with +0.45 m reach
    ank_y = np.where(t < 100 / fps, 0.55 - 0.50 * np.maximum(0.0, (t - apex_t) / (45 / fps)), 0.05)
    xy_fl[:, 15, 0] = 7.5 * t + 0.45
    xy_fl[:, 16, 0] = 7.5 * t + 0.42
    xy_fl[:, 15, 1] = ank_y
    xy_fl[:, 16, 1] = ank_y
    xy_fl[:, 13, 0] = 7.5 * t + 0.25
    xy_fl[:, 13, 1] = 0.5 * (hy + ank_y) + 0.05
    xy_fl[:, 14, 0] = 7.5 * t + 0.25
    xy_fl[:, 14, 1] = 0.5 * (hy + ank_y) + 0.05

    trial_fl = _make_trial(t_len, fps, xy_fl, "空中動作-GoPro")
    ann_fl = detect_long_jump_annotations(trial_fl, "flight")
    ev_fl = {e.key: e.frame for e in ann_fl.events}
    assert ev_fl["apex"] == 55
    assert ev_fl["landing"] >= 95
    lj_fl = compute_long_jump_analysis(trial_fl, execute_metrics(trial_fl, cfg.metrics), ann_fl)
    assert abs(lj_fl["flight_summary"]["apex_height_m"] - 1.65) < 0.02
    assert abs(lj_fl["flight_summary"]["landing_reach_m"] - 0.45) < 0.03


def test_svg_export_event_lines_crop_and_batch_long_jump(tmp_path: Path) -> None:
    from tests.test_phase1_api import _create_synthetic_norm_npz, _create_synthetic_video

    cam = tmp_path / "助走-SONY"
    v1 = _create_synthetic_video(cam / "1", fps=120.0, n_frames=90)
    v2 = _create_synthetic_video(cam / "2", fps=120.0, n_frames=90)
    norm_path = _create_synthetic_norm_npz(tmp_path / "camera_norm.npz")
    shutil.copytree(Path(__file__).resolve().parents[1] / "config", tmp_path / "config")

    bridge = WorkbenchBridge(project_root=tmp_path)
    cfg = bridge.get_default_config()

    ann = {
        "camera_role": "approach",
        "events": [{"key": "board", "label": "踏切付近", "frame": 65}],
        "steps": [
            {"frame": 15, "foot": "L"},
            {"frame": 40, "foot": "R"},
            {"frame": 65, "foot": "L"},
        ],
        "crop_range": [10, 75],
    }

    exp = bridge.export_trial(str(v1), str(norm_path), cfg, str(tmp_path / "out_single"), annotations=ann)
    svgs = exp["files"]["svgs"]
    csvs = exp["files"]["csvs"]
    assert any(p.endswith("_approach_steps.svg") for p in svgs)
    assert any(p.endswith("approach_steps.csv") for p in csvs)
    assert any(p.endswith("event_snapshots.csv") for p in csvs)

    for svg_p in svgs:
        txt = Path(svg_p).read_text(encoding="utf-8")
        assert "試技" not in txt

    # Verify stacked SVG contains event marker text
    stacked_p = next(p for p in svgs if p.endswith("_stacked.svg"))
    assert "踏切付近" in Path(stacked_p).read_text(encoding="utf-8")

    # Batch export with per-video in-memory annotations
    pipe = AnalysisPipeline()
    batch_out = tmp_path / "out_batch"
    rows = pipe.run_batch_dirs(
        [v1, v2],
        norm_path,
        PipelineConfig.from_dict(cfg),
        batch_out,
        annotations_by_video={str(v1): ann},
        default_camera_role="approach",
    )
    assert len(rows) == 2
    df = pd.read_csv(batch_out / "batch_summary.csv")
    assert "lj_role" in df.columns
    assert "lj_step_count" in df.columns
    assert int(df.iloc[0]["lj_step_count"]) == 2


def test_nice_axis_ticks_zero_anchored_and_role_descriptor(tmp_path: Path) -> None:
    from src.io.pose_loader import inspect_video_descriptor
    from src.visualization.svg_plotter import _compute_nice_axis
    from tests.test_phase1_api import _create_synthetic_norm_npz, _create_synthetic_video

    # Near-zero positive range expands to include 0 with nice 0.5 / 1.0 / 2.5 steps
    ymin, ymax, step, ticks = _compute_nice_axis(0.2, 2.3)
    assert ymin == 0.0
    assert 0.0 in ticks
    assert step in (0.5, 1.0)
    assert ymax >= 2.3

    # Signed range passes cleanly through 0
    ymin_s, ymax_s, step_s, ticks_s = _compute_nice_axis(-1.8, 3.7)
    assert ymin_s < 0.0 < ymax_s
    assert 0.0 in ticks_s
    assert step_s in (1.0, 2.0)

    # Far-from-zero angle range does not force 0
    ymin_a, ymax_a, _, ticks_a = _compute_nice_axis(115.0, 175.0)
    assert ymin_a >= 100.0
    assert 0.0 not in ticks_a

    # inspect_video_descriptor includes inferred_role and run_trial auto-detects from role-only annotations
    cam = tmp_path / "空中-GoPro"
    v1 = _create_synthetic_video(cam / "1", fps=120.0, n_frames=60)
    norm_path = _create_synthetic_norm_npz(tmp_path / "camera_norm.npz")
    shutil.copytree(Path(__file__).resolve().parents[1] / "config", tmp_path / "config")

    desc = inspect_video_descriptor(v1)
    assert desc["inferred_role"] == "flight"

    bridge = WorkbenchBridge(project_root=tmp_path)
    cfg = bridge.get_default_config()
    out = bridge.analyze_trial(
        str(v1),
        str(norm_path),
        cfg,
        annotations={"camera_role": "flight", "events": [], "steps": [], "crop_range": None},
    )
    assert out["annotations"]["camera_role"] == "flight"
    assert len(out["annotations"]["events"]) >= 2
