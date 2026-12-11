from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from src.bridge.api import WorkbenchBridge
from src.core.pipeline import AnalysisPipeline
from src.io.pose_loader import resolve_video_inputs
from src.models.config import PipelineConfig, SmoothingConfig


def _create_synthetic_video(
    folder: Path,
    fps: float = 120.0,
    n_frames: int = 80,
    width: int = 1280,
    height: int = 720,
) -> Path:
    data_dir = folder / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    t = np.arange(n_frames, dtype=np.float64) / fps
    xy = np.zeros((n_frames, 17, 2), dtype=np.float64)
    # Place person moving +X across image with realistic hip/knee/ankle offsets
    base_x = 200.0 + 400.0 * t
    base_y = 320.0 - 30.0 * np.sin(2.0 * np.pi * t)
    for j in range(17):
        xy[:, j, 0] = base_x
        xy[:, j, 1] = base_y + (j - 11) * 12.0
    # Left/right hip at 11, 12; shoulder at 5, 6; ankle at 15, 16
    xy[:, 5, 1] = base_y - 90.0
    xy[:, 6, 1] = base_y - 90.0
    xy[:, 11, 1] = base_y
    xy[:, 12, 1] = base_y
    xy[:, 15, 1] = base_y + 160.0
    xy[:, 16, 1] = base_y + 160.0
    scores = np.full((n_frames, 17), 0.95, dtype=np.float64)

    np.savez(
        data_dir / f"{folder.name}_pose.npz",
        keypoints_xy=xy,
        keypoints_score=scores,
        timestamps_sec=t,
    )
    meta = {
        "video": {
            "width": width,
            "height": height,
            "capture_fps": fps,
        },
        "tags": {
            "trial_id": folder.name,
            "camera_id": folder.parent.name,
            "session_id": "test_session",
        },
    }
    (folder / f"{folder.name}_metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )
    return folder


def _create_synthetic_norm_npz(path: Path, width: int = 1280, height: int = 720) -> Path:
    # Simple pixel-to-meter scaling homography (200 px = 1 m, y inverted)
    H = np.array(
        [
            [0.005, 0.0, 0.0],
            [0.0, -0.005, 3.6],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    K = np.eye(3, dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)
    np.savez(
        path,
        homography_matrix=H,
        camera_matrix=K,
        distortion_coefficients=dist,
        image_size=np.array([width, height], dtype=np.int32),
    )
    return path


def test_resolve_video_inputs_single_parent_and_dedup(tmp_path: Path) -> None:
    cam = tmp_path / "踏切左-SONY"
    v1 = _create_synthetic_video(cam / "1")
    v2 = _create_synthetic_video(cam / "2")
    v10 = _create_synthetic_video(cam / "10")
    empty_dir = tmp_path / "empty_folder"
    empty_dir.mkdir()

    # Single video folder
    res_single = resolve_video_inputs([str(v1)])
    assert len(res_single["videos"]) == 1
    assert res_single["videos"][0]["id"] == "1"

    # Parent folder auto-expansion + numeric sorting (1, 2, 10) + deduplication + invalid warning
    res_multi = resolve_video_inputs([str(cam), str(v2), str(empty_dir)])
    ids = [v["id"] for v in res_multi["videos"]]
    assert ids == ["1", "2", "10"]
    assert len(res_multi["warnings"]) == 1


def test_inspect_and_mid_hip_smoothing_preview(tmp_path: Path) -> None:
    cam = tmp_path / "camA"
    v1 = _create_synthetic_video(cam / "1")
    norm_path = _create_synthetic_norm_npz(tmp_path / "camera_norm.npz")

    bridge = WorkbenchBridge(project_root=tmp_path)
    shutil.copytree(Path(__file__).resolve().parents[1] / "config", tmp_path / "config")
    cfg = bridge.get_default_config()
    cfg["svg"]["comparison_filters"] = [
        {
            "method": "savgol",
            "cutoff_hz": 12.0,
            "order": 4,
            "window_ms": 45.0,
            "polyorder": 3,
            "diff_method": "central",
        }
    ]

    inspected = bridge.inspect_normalization(str(v1), str(norm_path), cfg)
    assert inspected["qc"]["resolution_match"] is True
    assert inspected["trial_meta"]["trial_id"] == "1"

    preview = bridge.preview_smoothing(str(v1), str(norm_path), cfg)
    encoded = json.dumps(preview, allow_nan=False, ensure_ascii=False)
    assert len(encoded) > 500
    assert len(preview["primary"]["x_m"]) == 80
    assert len(preview["primary"]["vx_mps"]) == 80
    assert len(preview["primary"]["vy_mps"]) == 80
    assert len(preview["comparisons"]) == 1
    assert "Savitzky-Golay" in preview["comparisons"][0]["label"]


def test_run_batch_dirs_subset(tmp_path: Path) -> None:
    cam = tmp_path / "camB"
    v1 = _create_synthetic_video(cam / "1")
    v2 = _create_synthetic_video(cam / "2")
    _v3 = _create_synthetic_video(cam / "3")
    norm_path = _create_synthetic_norm_npz(tmp_path / "camera_norm.npz")

    cfg = PipelineConfig.load_default()
    out_dir = tmp_path / "batch_out"
    pipe = AnalysisPipeline()
    rows = pipe.run_batch_dirs([v1, v2], norm_path, cfg, out_dir)
    assert len(rows) == 2
    assert [r["trial_id"] for r in rows] == ["1", "2"]
    assert (out_dir / "batch_summary.csv").exists()
    assert not (out_dir / "3").exists()


def test_split_smoothing_and_metrics_presets_crud(tmp_path: Path) -> None:
    shutil.copytree(Path(__file__).resolve().parents[1] / "config", tmp_path / "config")
    bridge = WorkbenchBridge(project_root=tmp_path)

    # Smoothing preset lifecycle
    sm_list = bridge.save_smoothing_preset(
        "jump_8hz",
        {
            "smoothing": {
                "method": "butterworth",
                "cutoff_hz": 8.0,
                "order": 4,
                "window_ms": 45.0,
                "polyorder": 3,
                "diff_method": "central",
            },
            "show_raw": False,
            "comparison_filters": [
                {
                    "method": "moving_average",
                    "cutoff_hz": 12.0,
                    "order": 4,
                    "window_ms": 35.0,
                    "polyorder": 3,
                    "diff_method": "central",
                }
            ],
        },
    )
    assert any(p["name"] == "jump_8hz" for p in sm_list)
    loaded_sm = bridge.load_smoothing_preset("jump_8hz")
    assert loaded_sm["smoothing"]["cutoff_hz"] == 8.0
    assert loaded_sm["show_raw"] is False
    assert len(loaded_sm["comparison_filters"]) == 1

    sm_after_del = bridge.delete_smoothing_preset("jump_8hz")
    assert all(p["name"] != "jump_8hz" for p in sm_after_del)

    # Metrics preset lifecycle
    m_list = bridge.save_metrics_preset(
        "sprint_core",
        {
            "metrics": [
                {
                    "id": "mh_vel",
                    "metric_type": "point_velocity",
                    "label": "腰速度",
                    "enabled": True,
                    "params": {"point": "mid_hip", "components": ["vx"], "diff_method": "central"},
                }
            ],
            "svg": {
                "layout": "individual",
                "style_preset": "paper",
                "fonttype": "path",
                "show_interpolated_style": False,
            },
        },
    )
    assert any(p["name"] == "sprint_core" for p in m_list)
    loaded_m = bridge.load_metrics_preset("sprint_core")
    assert len(loaded_m["metrics"]) == 1
    assert loaded_m["svg"]["style_preset"] == "paper"
    m_after_del = bridge.delete_metrics_preset("sprint_core")
    assert all(p["name"] != "sprint_core" for p in m_after_del)
