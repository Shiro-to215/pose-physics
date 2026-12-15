from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.trial import PoseTrial

COCO17_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]


def _load_skeleton_names() -> list[str]:
    cfg_path = Path(__file__).resolve().parents[2] / "config" / "skeleton_coco17.json"
    if cfg_path.exists():
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        names = data.get("keypoint_names")
        if isinstance(names, list) and len(names) == 17:
            return [str(n) for n in names]
    return list(COCO17_NAMES)


def _find_trial_files(pose_path: Path) -> tuple[Path, Path | None, Path | None, Path | None]:
    """Resolve trial directory, npz path, csv path, and metadata json path."""
    if pose_path.is_file():
        if pose_path.suffix.lower() == ".npz":
            trial_dir = pose_path.parent.parent if pose_path.parent.name == "data" else pose_path.parent
            meta_candidates = sorted(trial_dir.glob("*_metadata.json"))
            return trial_dir, pose_path, None, meta_candidates[0] if meta_candidates else None
        if pose_path.suffix.lower() == ".csv":
            trial_dir = pose_path.parent.parent if pose_path.parent.name == "data" else pose_path.parent
            meta_candidates = sorted(trial_dir.glob("*_metadata.json"))
            return trial_dir, None, pose_path, meta_candidates[0] if meta_candidates else None
        raise ValueError(f"Unsupported pose file type: {pose_path}")

    if not pose_path.is_dir():
        raise FileNotFoundError(f"Pose directory or file not found: {pose_path}")

    trial_dir = pose_path
    data_dir = trial_dir / "data"
    search_dirs = [data_dir, trial_dir] if data_dir.is_dir() else [trial_dir]

    npz_path: Path | None = None
    csv_path: Path | None = None
    for d in search_dirs:
        npzs = sorted(d.glob("*_pose.npz"))
        if npzs:
            npz_path = npzs[0]
            break
    for d in search_dirs:
        csvs = sorted(d.glob("*_keypoints.csv"))
        if csvs:
            csv_path = csvs[0]
            break

    meta_candidates = sorted(trial_dir.glob("*_metadata.json"))
    meta_path = meta_candidates[0] if meta_candidates else None
    if npz_path is None and csv_path is None:
        raise FileNotFoundError(
            f"No *_pose.npz or *_keypoints.csv found in {trial_dir} (checked data/ and root)."
        )
    return trial_dir, npz_path, csv_path, meta_path


def _infer_ids(trial_dir: Path, metadata: dict[str, Any]) -> tuple[str, str, str]:
    tags = metadata.get("tags", {}) if isinstance(metadata, dict) else {}
    trial_id = str(tags.get("trial_id") or trial_dir.name)
    camera_id = str(tags.get("camera_id") or tags.get("source_parent_folder") or "")
    session_id = str(tags.get("session_id") or "")
    parts = trial_dir.parts
    if not camera_id and len(parts) >= 2:
        camera_id = parts[-2]
    if not session_id and len(parts) >= 3:
        session_id = parts[-3]
    return session_id, camera_id, trial_id


def _load_from_csv(csv_path: Path, metadata: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    kp_names = _load_skeleton_names()
    t_len = len(df)
    xy = np.full((t_len, 17, 2), np.nan, dtype=np.float64)
    scores = np.full((t_len, 17), np.nan, dtype=np.float64)
    for j, name in enumerate(kp_names):
        if f"{name}_x" in df.columns and f"{name}_y" in df.columns:
            xy[:, j, 0] = pd.to_numeric(df[f"{name}_x"], errors="coerce").to_numpy(dtype=np.float64)
            xy[:, j, 1] = pd.to_numeric(df[f"{name}_y"], errors="coerce").to_numpy(dtype=np.float64)
        if f"{name}_score" in df.columns:
            scores[:, j] = pd.to_numeric(df[f"{name}_score"], errors="coerce").to_numpy(dtype=np.float64)
    if "time_seconds" in df.columns:
        ts = pd.to_numeric(df["time_seconds"], errors="coerce").to_numpy(dtype=np.float64)
    else:
        fps = float(metadata.get("video", {}).get("capture_fps") or 60.0)
        ts = np.arange(t_len, dtype=np.float64) / fps
    return xy, scores, ts


def load_pose_trial(pose_dir: Path | str) -> PoseTrial:
    """Load a ViTPose trial (*_pose.npz + *_metadata.json, or *_keypoints.csv fallback)."""
    pose_path = Path(pose_dir)
    trial_dir, npz_path, csv_path, meta_path = _find_trial_files(pose_path)

    metadata: dict[str, Any] = {}
    if meta_path is not None and meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    flip_px: np.ndarray | None = None
    jump_px: np.ndarray | None = None
    q_flags: np.ndarray | None = None

    if npz_path is not None:
        with np.load(npz_path, allow_pickle=True) as data:
            raw_xy = np.asarray(data["keypoints_xy"], dtype=np.float64)
            scores = np.asarray(data["keypoints_score"], dtype=np.float64)
            if "timestamps_sec" in data:
                ts = np.asarray(data["timestamps_sec"], dtype=np.float64)
            elif "pts_sec" in data:
                ts = np.asarray(data["pts_sec"], dtype=np.float64)
            else:
                fps_fallback = float(metadata.get("video", {}).get("capture_fps") or 60.0)
                ts = np.arange(raw_xy.shape[0], dtype=np.float64) / fps_fallback
            if "flip_consistency_px" in data:
                flip_px = np.asarray(data["flip_consistency_px"], dtype=np.float64)
            if "keypoint_jump_px" in data:
                jump_px = np.asarray(data["keypoint_jump_px"], dtype=np.float64)
            if "frame_quality_flags" in data:
                q_flags = np.asarray(data["frame_quality_flags"], dtype=np.uint16)
    else:
        assert csv_path is not None
        raw_xy, scores, ts = _load_from_csv(csv_path, metadata)

    if raw_xy.ndim != 3 or raw_xy.shape[1:] != (17, 2):
        raise ValueError(f"Expected keypoints_xy shape (T, 17, 2), got {raw_xy.shape} in {pose_path}")

    video_meta = metadata.get("video", {}) if isinstance(metadata, dict) else {}
    fps_val = video_meta.get("capture_fps") or video_meta.get("playback_fps")
    if fps_val and float(fps_val) > 0:
        fps = float(fps_val)
    elif len(ts) >= 2:
        dt = float(np.median(np.diff(ts)))
        fps = 1.0 / dt if dt > 0 else 60.0
    else:
        fps = 60.0

    width = int(video_meta.get("width") or 0)
    height = int(video_meta.get("height") or 0)
    if width <= 0 or height <= 0:
        raise ValueError(
            f"Video width/height missing in metadata for {trial_dir}. "
            "Ensure *_metadata.json is present."
        )

    session_id, camera_id, trial_id = _infer_ids(trial_dir, metadata)
    time_axis = ts - ts[0] if len(ts) > 0 else ts.copy()

    return PoseTrial(
        trial_id=trial_id,
        camera_id=camera_id,
        session_id=session_id,
        pose_dir=trial_dir,
        timestamps_sec=ts,
        time_axis_sec=time_axis,
        fps=fps,
        image_size=(width, height),
        raw_xy_px=raw_xy,
        scores=scores,
        flip_consistency_px=flip_px,
        keypoint_jump_px=jump_px,
        frame_quality_flags=q_flags,
        metadata=metadata,
    )


def _is_video_dir(folder: Path) -> bool:
    """Return True if folder directly or via data/ contains ViTPose pose files."""
    data_dir = folder / "data"
    return (
        (data_dir.is_dir() and (any(data_dir.glob("*_pose.npz")) or any(data_dir.glob("*_keypoints.csv"))))
        or any(folder.glob("*_pose.npz"))
        or any(folder.glob("*_keypoints.csv"))
    )


def _trial_sort_key(p: Path) -> tuple[int, int | str]:
    if p.name.isdigit():
        return (0, int(p.name))
    return (1, p.name)


def discover_trials(camera_dir: Path | str) -> list[Path]:
    """Find trial directories under a camera directory, sorted numerically when possible."""
    root = Path(camera_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Batch directory not found: {root}")

    trials = [child for child in root.iterdir() if child.is_dir() and _is_video_dir(child)]
    return sorted(trials, key=_trial_sort_key)


def inspect_video_descriptor(pose_dir: Path | str) -> dict[str, Any]:
    """Load lightweight metadata and dimensions for a single video folder."""
    from src.metrics.long_jump import infer_camera_role

    trial = load_pose_trial(pose_dir)
    return {
        "id": trial.trial_id,
        "pose_dir": str(trial.pose_dir),
        "camera_id": trial.camera_id,
        "session_id": trial.session_id,
        "fps": float(trial.fps),
        "image_size": list(trial.image_size),
        "total_frames": int(trial.raw_xy_px.shape[0]),
        "enabled": True,
        "inferred_role": infer_camera_role(trial.camera_id, str(trial.pose_dir)),
    }


def resolve_video_inputs(paths: list[str | Path]) -> dict[str, Any]:
    """Resolve dropped/selected paths (single video, parent folder, or multiple folders) into descriptors."""
    candidate_dirs: list[Path] = []
    warnings: list[str] = []

    for raw in paths:
        p = Path(raw)
        if not p.exists():
            warnings.append(f"パスが見つかりません: {p}")
            continue
        if p.is_file():
            if p.suffix.lower() in {".npz", ".csv"}:
                try:
                    t_dir, _, _, _ = _find_trial_files(p)
                    candidate_dirs.append(t_dir)
                except Exception as exc:
                    warnings.append(f"対象外ファイル ({p.name}): {exc}")
            else:
                warnings.append(f"動画フォルダではないためスキップしました: {p.name}")
            continue

        if _is_video_dir(p):
            candidate_dirs.append(p)
        else:
            children = discover_trials(p)
            if children:
                candidate_dirs.extend(children)
            else:
                warnings.append(f"フォルダ内に骨格データ (*_pose.npz / *_keypoints.csv) が見つかりません: {p.name}")

    # Deduplicate while preserving deterministic numeric sort order
    unique_map: dict[str, Path] = {}
    for d in candidate_dirs:
        key = str(d.resolve())
        if key not in unique_map:
            unique_map[key] = d

    descriptors: list[dict[str, Any]] = []
    for d in sorted(unique_map.values(), key=_trial_sort_key):
        try:
            descriptors.append(inspect_video_descriptor(d))
        except Exception as exc:
            warnings.append(f"読込失敗 ({d.name}): {exc}")

    return {"videos": descriptors, "warnings": warnings}
