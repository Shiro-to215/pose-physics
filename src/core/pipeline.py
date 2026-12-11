from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from src.core.normalize import normalize_trial
from src.core.preprocess import preprocess_trial
from src.core.smoothing import compare_smoothers, smooth_trajectory, smoothing_label
from src.io.norm_loader import load_normalization
from src.io.pose_loader import discover_trials, load_pose_trial
from src.metrics.kinematics import _differentiate_2d
from src.metrics.registry import execute_metrics
from src.metrics.virtual_points import PointStore
from src.models.config import PipelineConfig
from src.models.trial import NormalizationModel, PipelineOutput, PoseTrial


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
    ) -> dict[str, Any]:
        """Run Stages 1-3 and compute Mid-Hip trajectory (X, Y) and velocity (Vx, Vy) curves."""
        trial, norm = self._prepare_normalized_trial(pose_dir, norm_source, config)
        trial.smooth_xy_m = smooth_trajectory(
            trial.norm_xy_m, trial.valid_mask, trial.fps, config.smoothing
        )
        comparison_trajs = compare_smoothers(
            trial.norm_xy_m,
            trial.valid_mask,
            trial.fps,
            config.svg.comparison_filters,
        )

        def _extract_mid_hip(xy_m: Any, diff_method: str, window_ms: float) -> tuple[dict[str, Any], Any]:
            store = PointStore(xy_m, trial.valid_mask, trial.interpolated_mask)
            mh_xy, mh_valid, mh_interp = store.get("mid_hip")
            vx, vy = _differentiate_2d(
                mh_xy, mh_valid, trial.timestamps_sec, trial.fps, diff_method, window_ms=window_ms
            )
            return {
                "x_m": mh_xy[:, 0],
                "y_m": mh_xy[:, 1],
                "vx_mps": vx,
                "vy_mps": vy,
            }, mh_interp

        raw_curve, mh_interp = _extract_mid_hip(trial.norm_xy_m, "central", 45.0)
        primary_curve, _ = _extract_mid_hip(
            trial.smooth_xy_m, config.smoothing.diff_method, config.smoothing.window_ms
        )
        comp_curves = []
        for ccfg, (clabel, cxy) in zip(config.svg.comparison_filters, comparison_trajs.items()):
            ccurve, _ = _extract_mid_hip(cxy, ccfg.diff_method, ccfg.window_ms)
            comp_curves.append({"label": clabel, **ccurve})

        return {
            "trial": trial,
            "norm": norm,
            "interpolated_mask": mh_interp,
            "raw": {"label": "生データ", **raw_curve},
            "primary": {"label": smoothing_label(config.smoothing), **primary_curve},
            "comparisons": comp_curves,
        }

    def run_trial(
        self,
        pose_dir: Path | str,
        norm_source: Path | str | NormalizationModel,
        config: PipelineConfig,
    ) -> PipelineOutput:
        # Stage 1 & 2: Load, Preprocess & Coordinate Normalization
        trial, norm = self._prepare_normalized_trial(pose_dir, norm_source, config)

        # Stage 3: Signal Smoothing (+ optional filter comparisons)
        trial.smooth_xy_m = smooth_trajectory(
            trial.norm_xy_m, trial.valid_mask, trial.fps, config.smoothing
        )
        comparison_trajs = compare_smoothers(
            trial.norm_xy_m,
            trial.valid_mask,
            trial.fps,
            config.svg.comparison_filters,
        )

        # Stage 4: Pluggable Metrics DAG
        metrics = execute_metrics(trial, config.metrics, comparison_trajs)

        return PipelineOutput(
            trial=trial,
            norm=norm,
            metrics=metrics,
            config=config,
            comparison_trajectories=comparison_trajs,
        )

    def run_batch_dirs(
        self,
        pose_dirs: list[Path | str],
        norm_path: Path | str,
        config: PipelineConfig,
        output_dir: Path | str,
        progress_cb: Callable[[int, int, str], None] | None = None,
    ) -> list[dict]:
        """Run an explicit list of video folders, exporting each and writing batch_summary.csv."""
        from src.io.exporter import export_batch_summary, export_trial_outputs

        trials = [Path(p) for p in pose_dirs]
        norm = load_normalization(norm_path)
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        rows: list[dict] = []
        used_names: dict[str, int] = {}
        total = len(trials)
        for idx, trial_dir in enumerate(trials):
            trial_name = trial_dir.name
            if progress_cb:
                progress_cb(idx, total, trial_name)
            try:
                res = self.run_trial(trial_dir, norm, config)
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
    return row
