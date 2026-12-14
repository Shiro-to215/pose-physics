from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.models.config import PipelineConfig, TrialAnnotations

QcStatus = Literal["ok", "warn", "error"]

# Outlier reason bitmask constants
REASON_MISSING = 1
REASON_LOW_SCORE = 2
REASON_HIGH_FLIP = 4
REASON_JUMP = 8
REASON_EDGE_MARGIN = 16


@dataclass
class NormalizationModel:
    """Unified camera calibration + homography model."""

    schema_version: str
    camera_matrix: np.ndarray
    undistort_camera_matrix: np.ndarray
    distortion_coefficients: np.ndarray
    homography_matrix: np.ndarray
    image_size: tuple[int, int]  # (width, height)
    plane_size_m: tuple[float, float] | None = None
    coordinate_system: str = "vertical_plane_m_origin_left_bottom_y_up"
    calib_rmse_px: float | None = None
    source_path: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SegmentQc:
    """Spatial consistency report for an anatomical body segment."""

    name: str
    label_ja: str
    median_m: float | None
    cv_pct: float | None
    early_m: float | None
    mid_m: float | None
    late_m: float | None


@dataclass
class QualityReport:
    """Quality diagnostics produced across preprocessing and normalization."""

    resolution_match: bool
    pose_image_size: tuple[int, int]
    norm_image_size: tuple[int, int]
    total_frames: int
    active_start_frame: int
    active_end_frame: int  # exclusive index
    active_frame_count: int
    interpolation_ratio_pct: float
    jump_outlier_count: int
    edge_excluded_count: int
    projective_w_min: float | None
    projective_w_max: float | None
    x_flipped: bool
    ground_y_offset_m: float
    segments: list[SegmentQc] = field(default_factory=list)
    status: QcStatus = "ok"
    warnings: list[str] = field(default_factory=list)


@dataclass
class PoseTrial:
    """Shared trial container passed across all 5 pipeline stages."""

    trial_id: str
    camera_id: str
    session_id: str
    pose_dir: Path
    timestamps_sec: np.ndarray  # (T,) float64
    time_axis_sec: np.ndarray  # (T,) float64
    fps: float
    image_size: tuple[int, int]  # (width, height)
    raw_xy_px: np.ndarray  # (T, 17, 2) float64
    scores: np.ndarray  # (T, 17) float64
    clean_xy_px: np.ndarray = field(default_factory=lambda: np.zeros((0, 17, 2), dtype=np.float64))
    flip_consistency_px: np.ndarray | None = None  # (T, 17) float64
    keypoint_jump_px: np.ndarray | None = None  # (T, 17) float64
    frame_quality_flags: np.ndarray | None = None  # (T,) uint16
    valid_mask: np.ndarray = field(default_factory=lambda: np.zeros((0, 17), dtype=bool))
    interpolated_mask: np.ndarray = field(default_factory=lambda: np.zeros((0, 17), dtype=bool))
    outlier_reason: np.ndarray = field(default_factory=lambda: np.zeros((0, 17), dtype=np.uint8))
    active_slice: slice = field(default_factory=lambda: slice(0, 0))
    norm_xy_m: np.ndarray = field(default_factory=lambda: np.zeros((0, 17, 2), dtype=np.float64))
    smooth_xy_m: np.ndarray = field(default_factory=lambda: np.zeros((0, 17, 2), dtype=np.float64))
    qc: QualityReport | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MetricSeries:
    """Single scalar time series within a MetricResult."""

    key: str
    label: str
    unit: str
    values: np.ndarray  # (T,) float64
    raw_values: np.ndarray  # (T,) float64
    interpolated_mask: np.ndarray  # (T,) bool
    comparison_values: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class MetricResult:
    """Output produced by a registered metric plugin."""

    spec_id: str
    metric_type: str
    label: str
    series: list[MetricSeries]
    summary: dict[str, Any] = field(default_factory=dict)
    overlay_meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineOutput:
    """Complete result of running the 5-stage analysis pipeline."""

    trial: PoseTrial
    norm: NormalizationModel | None
    metrics: dict[str, MetricResult]
    config: PipelineConfig
    comparison_trajectories: dict[str, np.ndarray] = field(default_factory=dict)
    annotations: TrialAnnotations | None = None
    long_jump: dict[str, Any] | None = None
