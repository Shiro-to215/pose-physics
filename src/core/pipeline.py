from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from src.core.normalize import normalize_trial
from src.core.preprocess import preprocess_trial
from src.core.smoothing import (
    _contiguous_true_runs,
    compare_smoothers,
    compute_winter_residual_analysis,
    smooth_trajectory,
    smoothing_label,
)
from src.io.norm_loader import load_normalization
from src.io.pose_loader import discover_trials, load_pose_trial
from src.metrics.kinematics import _differentiate_2d
from src.metrics.long_jump import (
    compute_long_jump_analysis,
    detect_long_jump_annotations,
    infer_camera_role,
)
from src.metrics.registry import execute_metrics
from src.metrics.virtual_points import PointStore
from src.models.config import CameraRole, PipelineConfig, TrialAnnotations
from src.models.trial import NormalizationModel, PipelineOutput, PoseTrial

import numpy as np


class AnalysisPipeline:
    """Orchestrates the 5-stage biomechanics analysis pipeline."""

    def _prepare_normalized_trial(
        self,
        pose_dir: Path | str,
        norm_source: Path | str | NormalizationModel,
        config: PipelineConfig,
    ) -> tuple[PoseTrial, NormalizationModel]:
        trial = load_pose_trial(pose_dir)
        norm = (
            norm_source
            if isinstance(norm_source, NormalizationModel)
            else load_normalization(norm_source)
        )
        trial = preprocess_trial(trial, config.preprocess)
        trial = normalize_trial(trial, norm, config.normalize)
        return trial, norm

    def inspect_normalization(
        self,
        pose_dir: Path | str,
        norm_source: Path | str | NormalizationModel,
        config: PipelineConfig,
    ) -> tuple[PoseTrial, NormalizationModel]:
        """Run Stages 1-2 (preprocess + coordinate normalization + QC) for Step 1 inspection."""
        return self._prepare_normalized_trial(pose_dir, norm_source, config)

    def preview_mid_hip_smoothing(
        self,
        pose_dir: Path | str,
        norm_source: Path | str | NormalizationModel,
        config: PipelineConfig,
        target_point: str = "mid_hip",
    ) -> dict[str, Any]:
        """Run Stages 1-3 and compute target-point curves, quantitative metrics, and Winter residual analysis."""
        trial, norm = self._prepare_normalized_trial(pose_dir, norm_source, config)
        trial.smooth_xy_m = smooth_trajectory(
            trial.norm_xy_m,
            trial.valid_mask,
            trial.fps,
            config.smoothing,
            scores=trial.scores,
            interpolated_mask=trial.interpolated_mask,
        )
        comparison_trajs = compare_smoothers(
            trial.norm_xy_m,
            trial.valid_mask,
            trial.fps,
            config.svg.comparison_filters,
            scores=trial.scores,
            interpolated_mask=trial.interpolated_mask,
        )

        sl = (
            trial.active_slice
            if trial.active_slice.stop > trial.active_slice.start
            else slice(0, len(trial.timestamps_sec))
        )

        def _extract_target(
            xy_m: Any,
            diff_method: str,
            window_ms: float,
            raw_ref_xy: np.ndarray | None,
        ) -> tuple[dict[str, Any], Any, np.ndarray]:
            store = PointStore(xy_m, trial.valid_mask, trial.interpolated_mask)
            pt_xy, pt_valid, pt_interp = store.get(target_point)
            vx, vy = _differentiate_2d(
                pt_xy, pt_valid, trial.timestamps_sec, trial.fps, diff_method, window_ms=window_ms
            )
            metrics = _compute_preview_metrics(
                pt_xy, raw_ref_xy, vx, vy, trial.timestamps_sec, sl
            )
            return (
                {
                    "x_m": pt_xy[:, 0],
                    "y_m": pt_xy[:, 1],
                    "vx_mps": vx,
                    "vy_mps": vy,
                    "metrics": metrics,
                },
                pt_interp,
                pt_xy,
            )

        raw_curve, pt_interp, raw_pt_xy = _extract_target(
            trial.norm_xy_m, "central", 45.0, None
        )
        primary_curve, _, _ = _extract_target(
            trial.smooth_xy_m,
            config.smoothing.diff_method,
            config.smoothing.window_ms,
            raw_pt_xy,
        )
        comp_curves = []
        for ccfg, (clabel, cxy) in zip(config.svg.comparison_filters, comparison_trajs.items()):
            ccurve, _, _ = _extract_target(cxy, ccfg.diff_method, ccfg.window_ms, raw_pt_xy)
            comp_curves.append({"label": clabel, **ccurve})

        residual = compute_winter_residual_analysis(
            trial.norm_xy_m,
            trial.valid_mask,
            trial.fps,
            target_point,
            trial.active_slice,
            effective_order=config.smoothing.order,
            winter_correction=config.smoothing.winter_correction,
            interpolated_mask=trial.interpolated_mask,
            hampel_enabled=config.smoothing.hampel_enabled,
            hampel_window_ms=config.smoothing.hampel_window_ms,
            hampel_n_sigma=config.smoothing.hampel_n_sigma,
        )

        return {
            "trial": trial,
            "norm": norm,
            "target_point": target_point,
            "interpolated_mask": pt_interp,
            "raw": {"label": "生データ", **raw_curve},
            "primary": {"label": smoothing_label(config.smoothing), **primary_curve},
            "comparisons": comp_curves,
            "residual_analysis": residual,
        }

    def detect_long_jump_events(
        self,
        pose_dir: Path | str,
        norm_source: Path | str | NormalizationModel,
        config: PipelineConfig,
        camera_role: CameraRole | None = None,
        step_method: str = "ankle_y_min",
    ) -> TrialAnnotations:
        """Run Stages 1-3 and auto-detect Long Jump events/steps."""
        trial, _ = self._prepare_normalized_trial(pose_dir, norm_source, config)
        trial.smooth_xy_m = smooth_trajectory(
            trial.norm_xy_m,
            trial.valid_mask,
            trial.fps,
            config.smoothing,
            scores=trial.scores,
            interpolated_mask=trial.interpolated_mask,
        )
        role = camera_role or infer_camera_role(trial.camera_id, str(trial.pose_dir))
        sm = "zeni" if step_method == "zeni" else "ankle_y_min"
        return detect_long_jump_annotations(
            trial,
            role,
            step_method=sm,  # type: ignore[arg-type]
            diff_method=config.smoothing.diff_method,
            window_ms=config.smoothing.window_ms,
        )

    def run_trial(
        self,
        pose_dir: Path | str,
        norm_source: Path | str | NormalizationModel,
        config: PipelineConfig,
        annotations: TrialAnnotations | dict[str, Any] | None = None,
    ) -> PipelineOutput:
        # Stage 1 & 2: Load, Preprocess & Coordinate Normalization
        trial, norm = self._prepare_normalized_trial(pose_dir, norm_source, config)

        # Stage 3: Signal Smoothing (+ optional filter comparisons)
        trial.smooth_xy_m = smooth_trajectory(
            trial.norm_xy_m,
            trial.valid_mask,
            trial.fps,
            config.smoothing,
            scores=trial.scores,
            interpolated_mask=trial.interpolated_mask,
        )
        comparison_trajs = compare_smoothers(
            trial.norm_xy_m,
            trial.valid_mask,
            trial.fps,
            config.svg.comparison_filters,
            scores=trial.scores,
            interpolated_mask=trial.interpolated_mask,
        )

        # Stage 4: Pluggable Metrics DAG
        metrics = execute_metrics(trial, config.metrics, comparison_trajs)

        # Stage 5: Long Jump Domain Annotations & Event/Step Analysis
        if isinstance(annotations, TrialAnnotations):
            ann = annotations
        elif isinstance(annotations, dict):
            ann = TrialAnnotations.from_dict(annotations)
        else:
            role = infer_camera_role(trial.camera_id, str(trial.pose_dir))
            ann = detect_long_jump_annotations(
                trial,
                role,
                diff_method=config.smoothing.diff_method,
                window_ms=config.smoothing.window_ms,
            )
        if not ann.events and not ann.steps:
            detected = detect_long_jump_annotations(
                trial,
                ann.camera_role,
                diff_method=config.smoothing.diff_method,
                window_ms=config.smoothing.window_ms,
            )
            detected.crop_range = ann.crop_range
            ann = detected
        lj_data = compute_long_jump_analysis(
            trial,
            metrics,
            ann,
            diff_method=config.smoothing.diff_method,
            window_ms=config.smoothing.window_ms,
        )

        return PipelineOutput(
            trial=trial,
            norm=norm,
            metrics=metrics,
            config=config,
            comparison_trajectories=comparison_trajs,
            annotations=ann,
            long_jump=lj_data,
        )

    def run_batch_dirs(
        self,
        pose_dirs: list[Path | str],
        norm_path: Path | str,
        config: PipelineConfig,
        output_dir: Path | str,
        progress_cb: Callable[[int, int, str], None] | None = None,
        annotations_by_video: dict[str, dict[str, Any]] | None = None,
        default_camera_role: CameraRole | None = None,
    ) -> list[dict]:
        """Run an explicit list of video folders, exporting each and writing batch_summary.csv."""
        from src.io.exporter import export_batch_summary, export_trial_outputs

        trials = [Path(p) for p in pose_dirs]
        norm = load_normalization(norm_path)
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        ann_map = annotations_by_video or {}

        rows: list[dict] = []
        used_names: dict[str, int] = {}
        total = len(trials)
        for idx, trial_dir in enumerate(trials):
            trial_name = trial_dir.name
            if progress_cb:
                progress_cb(idx, total, trial_name)
            try:
                ann_entry = ann_map.get(str(trial_dir)) or ann_map.get(str(trial_dir.resolve()))
                if ann_entry is None and default_camera_role is not None:
                    ann_obj: TrialAnnotations | dict[str, Any] | None = self.detect_long_jump_events(
                        trial_dir, norm, config, camera_role=default_camera_role
                    )
                else:
                    ann_obj = ann_entry
                res = self.run_trial(trial_dir, norm, config, annotations=ann_obj)
                base_folder = trial_name
                if base_folder in used_names:
                    used_names[base_folder] += 1
                    folder_name = f"{base_folder}_{used_names[base_folder]}"
                else:
                    used_names[base_folder] = 1
                    folder_name = base_folder
                trial_out_dir = out_root / folder_name
                exported = export_trial_outputs(res, trial_out_dir)
                rows.append(_build_batch_row(res, trial_dir, exported, error=None))
            except Exception as exc:
                rows.append(
                    {
                        "trial_id": trial_name,
                        "pose_dir": str(trial_dir),
                        "status": "error",
                        "error": str(exc),
                    }
                )
        if progress_cb:
            progress_cb(total, total, "done")
        export_batch_summary(rows, out_root)
        return rows

    def run_batch(
        self,
        batch_root: Path | str,
        norm_path: Path | str,
        config: PipelineConfig,
        output_dir: Path | str,
        progress_cb: Callable[[int, int, str], None] | None = None,
    ) -> list[dict]:
        """Run all trials in a camera folder, exporting each and writing batch_summary.csv."""
        return self.run_batch_dirs(
            discover_trials(batch_root),
            norm_path=norm_path,
            config=config,
            output_dir=output_dir,
            progress_cb=progress_cb,
        )


def _compute_preview_metrics(
    xy: np.ndarray,
    raw_ref_xy: np.ndarray | None,
    vx: np.ndarray,
    vy: np.ndarray,
    ts: np.ndarray,
    active_slice: slice,
) -> dict[str, float | None]:
    """Compute quantitative smoothing diagnostics over the active frame range."""
    pos_rms_mm: float | None = 0.0
    if raw_ref_xy is not None:
        d = xy[active_slice] - raw_ref_xy[active_slice]
        fin = np.isfinite(d[:, 0]) & np.isfinite(d[:, 1])
        if np.any(fin):
            pos_rms_mm = 1000.0 * float(np.sqrt(np.mean(d[fin, 0] ** 2 + d[fin, 1] ** 2)))
        else:
            pos_rms_mm = None

    vx_sl = vx[active_slice]
    vy_sl = vy[active_slice]
    ts_sl = ts[active_slice]
    vx_fin = vx_sl[np.isfinite(vx_sl)]
    vy_fin = vy_sl[np.isfinite(vy_sl)]
    vx_max = float(np.max(np.abs(vx_fin))) if vx_fin.size > 0 else None
    vy_max = float(np.max(np.abs(vy_fin))) if vy_fin.size > 0 else None

    jitters: list[np.ndarray] = []
    fin_v = np.isfinite(vx_sl) & np.isfinite(vy_sl)
    for s, e in _contiguous_true_runs(fin_v):
        if e - s < 4:
            continue
        ax = np.gradient(vx_sl[s:e], ts_sl[s:e])
        ay = np.gradient(vy_sl[s:e], ts_sl[s:e])
        jitters.append(np.diff(ax) ** 2 + np.diff(ay) ** 2)
    acc_jitter = float(np.sqrt(np.mean(np.concatenate(jitters)))) if jitters else None

    return {
        "pos_rms_mm": pos_rms_mm,
        "vx_max_mps": vx_max,
        "vy_max_mps": vy_max,
        "acc_jitter": acc_jitter,
    }


def _build_batch_row(
    output: PipelineOutput,
    trial_dir: Path,
    exported: dict[str, list[str]],
    error: str | None = None,
) -> dict:
    qc = output.trial.qc
    row: dict = {
        "session_id": output.trial.session_id,
        "camera_id": output.trial.camera_id,
        "trial_id": output.trial.trial_id,
        "pose_dir": str(trial_dir),
        "fps": round(output.trial.fps, 3),
        "total_frames": qc.total_frames if qc else 0,
        "active_frames": qc.active_frame_count if qc else 0,
        "interpolation_ratio_pct": round(qc.interpolation_ratio_pct, 2) if qc else 0.0,
        "jump_outlier_count": qc.jump_outlier_count if qc else 0,
        "edge_excluded_count": qc.edge_excluded_count if qc else 0,
        "status": qc.status if qc else "ok",
        "warnings": "; ".join(qc.warnings) if qc else "",
        "svg_count": len(exported.get("svgs", [])),
        "error": error or "",
    }
    if qc:
        for seg in qc.segments:
            row[f"seg_{seg.name}_median_m"] = round(seg.median_m, 4) if seg.median_m is not None else None
            row[f"seg_{seg.name}_cv_pct"] = round(seg.cv_pct, 2) if seg.cv_pct is not None else None

    for m_id, mres in output.metrics.items():
        if mres.metric_type == "three_point_angle":
            row[f"{m_id}_min"] = mres.summary.get("min")
            row[f"{m_id}_max"] = mres.summary.get("max")
        else:
            for s in mres.series:
                s_sum = mres.summary.get(s.key, {})
                row[f"{m_id}_{s.key}_max"] = s_sum.get("max")
                row[f"{m_id}_{s.key}_mean"] = s_sum.get("mean")

    lj = output.long_jump or {}
    row["lj_role"] = lj.get("camera_role", "")
    app = lj.get("approach_summary") or {}
    to = lj.get("takeoff_summary") or {}
    flt = lj.get("flight_summary") or {}
    row["lj_step_count"] = app.get("step_count")
    row["lj_peak_step_vx_mps"] = round(app["peak_step_vx_mps"], 3) if app.get("peak_step_vx_mps") is not None else None
    row["lj_final_step_vx_mps"] = round(app["final_step_vx_mps"], 3) if app.get("final_step_vx_mps") is not None else None
    row["lj_contact_time_ms"] = round(to["contact_time_ms"], 1) if to.get("contact_time_ms") is not None else None
    row["lj_vx_td_mps"] = round(to["vx_td_mps"], 3) if to.get("vx_td_mps") is not None else None
    row["lj_vx_to_mps"] = round(to["vx_to_mps"], 3) if to.get("vx_to_mps") is not None else None
    row["lj_vy_to_mps"] = round(to["vy_to_mps"], 3) if to.get("vy_to_mps") is not None else None
    row["lj_takeoff_angle_deg"] = round(to["takeoff_angle_deg"], 2) if to.get("takeoff_angle_deg") is not None else None
    row["lj_apex_height_m"] = round(flt["apex_height_m"], 3) if flt.get("apex_height_m") is not None else None
    row["lj_flight_time_s"] = round(flt["flight_time_s"], 3) if flt.get("flight_time_s") is not None else None
    row["lj_landing_reach_m"] = round(flt["landing_reach_m"], 3) if flt.get("landing_reach_m") is not None else None
    return row
