from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

InterpolationMethod = Literal["linear", "cubic"]
GroundYMode = Literal["auto_ankle_p5", "board_origin", "manual"]
TimeZeroMode = Literal["video_start", "detection_start", "custom_frame"]
SmoothingMethod = Literal[
    "butterworth",
    "critically_damped",
    "weighted_whittaker",
    "rts_kalman",
    "savgol",
    "moving_average",
    "none",
]
DiffMethod = Literal["central", "savgol"]
SvgLayout = Literal["individual", "stacked", "both"]
SvgStylePreset = Literal["poster", "paper"]
SvgFontType = Literal["none", "path"]
CameraRole = Literal["approach", "takeoff", "flight"]


@dataclass
class LongJumpEvent:
    """Named frame-level event marker for Long Jump analysis."""

    key: str
    label: str
    frame: int

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LongJumpEvent:
        return cls(
            key=str(data["key"]),
            label=str(data.get("label", data["key"])),
            frame=int(data["frame"]),
        )


@dataclass
class StepContact:
    """Foot ground-contact frame for approach step segmentation."""

    frame: int
    foot: Literal["L", "R"] = "L"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StepContact:
        foot_raw = str(data.get("foot", "L")).upper()
        foot: Literal["L", "R"] = "R" if foot_raw == "R" else "L"
        return cls(frame=int(data["frame"]), foot=foot)


@dataclass
class TrialAnnotations:
    """Per-video Long Jump camera role, event markers, step contacts, and optional crop range."""

    camera_role: CameraRole = "takeoff"
    events: list[LongJumpEvent] = field(default_factory=list)
    steps: list[StepContact] = field(default_factory=list)
    crop_range: tuple[int, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrialAnnotations:
        role_raw = str(data.get("camera_role", "takeoff"))
        role: CameraRole = (
            role_raw if role_raw in ("approach", "takeoff", "flight") else "takeoff"
        )  # type: ignore[assignment]
        events = [LongJumpEvent.from_dict(e) for e in data.get("events", []) if "frame" in e]
        steps = [StepContact.from_dict(s) for s in data.get("steps", []) if "frame" in s]
        raw_crop = data.get("crop_range")
        crop: tuple[int, int] | None = None
        if isinstance(raw_crop, (list, tuple)) and len(raw_crop) == 2:
            s_f, e_f = int(raw_crop[0]), int(raw_crop[1])
            if e_f > s_f:
                crop = (s_f, e_f)
        return cls(camera_role=role, events=events, steps=steps, crop_range=crop)


@dataclass
class PreprocessConfig:
    """Parameters for per-keypoint outlier filtering and gap interpolation."""

    min_score: float = 0.45
    max_flip_px: float = 15.0
    max_jump_px: float = 60.0
    edge_margin_px: float = 20.0
    max_gap_frames: int = 10
    interpolation: InterpolationMethod = "linear"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PreprocessConfig:
        return cls(
            min_score=float(data.get("min_score", 0.45)),
            max_flip_px=float(data.get("max_flip_px", 15.0)),
            max_jump_px=float(data.get("max_jump_px", 60.0)),
            edge_margin_px=float(data.get("edge_margin_px", 20.0)),
            max_gap_frames=int(data.get("max_gap_frames", 10)),
            interpolation=str(data.get("interpolation", "linear")),  # type: ignore[arg-type]
        )


@dataclass
class NormalizeConfig:
    """Parameters for undistortion, homography, and coordinate/time conventions."""

    use_undistort: bool = True
    auto_flip_x_forward: bool = True
    ground_y_mode: GroundYMode = "auto_ankle_p5"
    manual_ground_y_m: float = 0.0
    time_zero_mode: TimeZeroMode = "video_start"
    time_zero_frame: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NormalizeConfig:
        return cls(
            use_undistort=bool(data.get("use_undistort", True)),
            auto_flip_x_forward=bool(data.get("auto_flip_x_forward", True)),
            ground_y_mode=str(data.get("ground_y_mode", "auto_ankle_p5")),  # type: ignore[arg-type]
            manual_ground_y_m=float(data.get("manual_ground_y_m", 0.0)),
            time_zero_mode=str(data.get("time_zero_mode", "video_start")),  # type: ignore[arg-type]
            time_zero_frame=int(data.get("time_zero_frame", 0)),
        )


DEFAULT_GROUP_CUTOFFS_HZ: dict[str, float] = {
    "trunk": 8.0,
    "mid": 10.0,
    "distal": 12.0,
}


@dataclass
class SmoothingConfig:
    """Signal smoothing parameters expressed in Hz or milliseconds."""

    method: SmoothingMethod = "butterworth"
    cutoff_hz: float = 12.0
    order: int = 4
    window_ms: float = 45.0
    polyorder: int = 3
    diff_method: DiffMethod = "central"
    winter_correction: bool = True
    hampel_enabled: bool = False
    hampel_window_ms: float = 35.0
    hampel_n_sigma: float = 3.0
    use_body_group_cutoffs: bool = False
    group_cutoffs_hz: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_GROUP_CUTOFFS_HZ)
    )
    whittaker_order: int = 3
    whittaker_robust: bool = False
    whittaker_auto_gcv: bool = False
    kalman_adaptive: bool = True
    bone_length_reg: bool = False
    bone_length_weight: float = 0.25

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SmoothingConfig:
        raw_groups = data.get("group_cutoffs_hz") or {}
        groups = dict(DEFAULT_GROUP_CUTOFFS_HZ)
        if isinstance(raw_groups, dict):
            for k in ("trunk", "mid", "distal"):
                if k in raw_groups and raw_groups[k] is not None:
                    groups[k] = float(raw_groups[k])
        w_order_raw = int(data.get("whittaker_order", 3))
        w_order = 2 if w_order_raw <= 2 else 3
        b_weight = min(2.0, max(0.0, float(data.get("bone_length_weight", 0.25))))
        return cls(
            method=str(data.get("method", "butterworth")),  # type: ignore[arg-type]
            cutoff_hz=float(data.get("cutoff_hz", 12.0)),
            order=int(data.get("order", 4)),
            window_ms=float(data.get("window_ms", 45.0)),
            polyorder=int(data.get("polyorder", 3)),
            diff_method=str(data.get("diff_method", "central")),  # type: ignore[arg-type]
            winter_correction=bool(data.get("winter_correction", True)),
            hampel_enabled=bool(data.get("hampel_enabled", False)),
            hampel_window_ms=float(data.get("hampel_window_ms", 35.0)),
            hampel_n_sigma=float(data.get("hampel_n_sigma", 3.0)),
            use_body_group_cutoffs=bool(data.get("use_body_group_cutoffs", False)),
            group_cutoffs_hz=groups,
            whittaker_order=w_order,
            whittaker_robust=bool(data.get("whittaker_robust", False)),
            whittaker_auto_gcv=bool(data.get("whittaker_auto_gcv", False)),
            kalman_adaptive=bool(data.get("kalman_adaptive", True)),
            bone_length_reg=bool(data.get("bone_length_reg", False)),
            bone_length_weight=b_weight,
        )


@dataclass
class MetricSpec:
    """Specification of a single user-configured metric."""

    id: str
    metric_type: str
    label: str
    params: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MetricSpec:
        return cls(
            id=str(data["id"]),
            metric_type=str(data["metric_type"]),
            label=str(data["label"]),
            params=dict(data.get("params", {})),
            enabled=bool(data.get("enabled", True)),
        )


@dataclass
class SvgExportConfig:
    """Settings controlling publication SVG rendering and filter comparisons."""

    layout: SvgLayout = "both"
    style_preset: SvgStylePreset = "poster"
    fonttype: SvgFontType = "none"
    show_raw: bool = True
    show_interpolated_style: bool = True
    comparison_filters: list[SmoothingConfig] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SvgExportConfig:
        comp = [
            SmoothingConfig.from_dict(c)
            for c in data.get("comparison_filters", [])
        ]
        return cls(
            layout=str(data.get("layout", "both")),  # type: ignore[arg-type]
            style_preset=str(data.get("style_preset", "poster")),  # type: ignore[arg-type]
            fonttype=str(data.get("fonttype", "none")),  # type: ignore[arg-type]
            show_raw=bool(data.get("show_raw", True)),
            show_interpolated_style=bool(data.get("show_interpolated_style", True)),
            comparison_filters=comp,
        )


@dataclass
class PipelineConfig:
    """Full end-to-end configuration for an analysis run or preset."""

    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    normalize: NormalizeConfig = field(default_factory=NormalizeConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    metrics: list[MetricSpec] = field(default_factory=list)
    svg: SvgExportConfig = field(default_factory=SvgExportConfig)
    preset_name: str = "default"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PipelineConfig:
        return cls(
            preprocess=PreprocessConfig.from_dict(data.get("preprocess", {})),
            normalize=NormalizeConfig.from_dict(data.get("normalize", {})),
            smoothing=SmoothingConfig.from_dict(data.get("smoothing", {})),
            metrics=[MetricSpec.from_dict(m) for m in data.get("metrics", [])],
            svg=SvgExportConfig.from_dict(data.get("svg", {})),
            preset_name=str(data.get("preset_name", "default")),
        )

    @classmethod
    def load_default(cls, config_dir: Path | None = None) -> PipelineConfig:
        root = config_dir or (Path(__file__).resolve().parents[2] / "config")
        pipe_path = root / "default_pipeline.json"
        metrics_path = root / "metrics_presets.json"
        pipe_data = json.loads(pipe_path.read_text(encoding="utf-8"))
        if metrics_path.exists():
            m_data = json.loads(metrics_path.read_text(encoding="utf-8"))
            pipe_data["metrics"] = m_data.get("default_metrics", [])
        return cls.from_dict(pipe_data)
