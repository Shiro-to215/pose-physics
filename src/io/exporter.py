from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.trial import PipelineOutput
from src.visualization.svg_plotter import export_svgs


def _build_timeseries_df(output: PipelineOutput) -> pd.DataFrame:
    t = output.trial
    data: dict[str, Any] = {
        "frame": np.arange(len(t.time_axis_sec), dtype=int),
        "time_sec": t.time_axis_sec,
        "timestamp_raw_sec": t.timestamps_sec,
    }
    for spec_id, mres in output.metrics.items():
        for s in mres.series:
            col_prefix = spec_id if len(mres.series) == 1 else f"{spec_id}_{s.key}"
            data[col_prefix] = s.values
            data[f"{col_prefix}_raw"] = s.raw_values
            data[f"{col_prefix}_interpolated"] = s.interpolated_mask.astype(int)
            for cname, cvals in s.comparison_values.items():
                safe_c = cname.replace(" ", "_").replace("(", "").replace(")", "")
                data[f"{col_prefix}_{safe_c}"] = cvals
    return pd.DataFrame(data)


def _build_summary_rows(output: PipelineOutput) -> list[dict[str, Any]]:
    t = output.trial
    qc = t.qc
    rows: list[dict[str, Any]] = []
    for spec_id, mres in output.metrics.items():
        for s in mres.series:
            if len(mres.series) == 1:
                stats = mres.summary
            else:
                stats = mres.summary.get(s.key, {})
            rows.append(
                {
                    "session_id": t.session_id,
                    "camera_id": t.camera_id,
                    "trial_id": t.trial_id,
                    "metric_id": spec_id,
                    "series_key": s.key,
                    "label": s.label,
                    "unit": s.unit,
                    "min": stats.get("min"),
                    "max": stats.get("max"),
                    "mean": stats.get("mean"),
                    "min_time_sec": stats.get("min_time_sec"),
                    "max_time_sec": stats.get("max_time_sec"),
                    "fps": t.fps,
                    "qc_status": qc.status if qc else "",
                    "interpolation_ratio_pct": qc.interpolation_ratio_pct if qc else None,
                }
            )
    return rows


def export_trial_outputs(output: PipelineOutput, output_dir: Path | str) -> dict[str, list[str]]:
    """Export SVGs, timeseries CSV, summary CSV, QC report, and config_used.json."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ts_df = _build_timeseries_df(output)
    ts_path = out_dir / "timeseries.csv"
    ts_df.to_csv(ts_path, index=False, encoding="utf-8-sig")

    sum_df = pd.DataFrame(_build_summary_rows(output))
    sum_path = out_dir / "summary.csv"
    sum_df.to_csv(sum_path, index=False, encoding="utf-8-sig")

    cfg_payload = output.config.to_dict()
    cfg_payload["inputs"] = {
        "pose_dir": str(output.trial.pose_dir),
        "norm_source": str(output.norm.source_path) if output.norm and output.norm.source_path else None,
        "fps": output.trial.fps,
        "image_size": list(output.trial.image_size),
    }
    if output.annotations is not None:
        cfg_payload["annotations"] = output.annotations.to_dict()
    if output.long_jump is not None:
        cfg_payload["long_jump"] = output.long_jump

    extra_csvs: list[str] = []
    if output.long_jump and output.long_jump.get("step_rows"):
        steps_path = out_dir / "approach_steps.csv"
        pd.DataFrame(output.long_jump["step_rows"]).to_csv(
            steps_path, index=False, encoding="utf-8-sig"
        )
        extra_csvs.append(str(steps_path))
    if output.long_jump and output.long_jump.get("event_snapshots"):
        snap_rows = []
        for ev in output.long_jump["event_snapshots"]:
            snap_rows.append(
                {
                    "event_key": ev["key"],
                    "event_label": ev["label"],
                    "frame": ev["frame"],
                    "time_sec": ev["time_sec"],
                    **ev.get("values", {}),
                }
            )
        ev_path = out_dir / "event_snapshots.csv"
        pd.DataFrame(snap_rows).to_csv(ev_path, index=False, encoding="utf-8-sig")
        extra_csvs.append(str(ev_path))

    if output.trial.qc is not None:
        qc = output.trial.qc
        cfg_payload["qc"] = {
            "status": qc.status,
            "resolution_match": qc.resolution_match,
            "active_start_frame": qc.active_start_frame,
            "active_end_frame": qc.active_end_frame,
            "interpolation_ratio_pct": qc.interpolation_ratio_pct,
            "jump_outlier_count": qc.jump_outlier_count,
            "edge_excluded_count": qc.edge_excluded_count,
            "projective_w_min": qc.projective_w_min,
            "projective_w_max": qc.projective_w_max,
            "x_flipped": qc.x_flipped,
            "ground_y_offset_m": qc.ground_y_offset_m,
            "warnings": qc.warnings,
            "segments": [
                {
                    "name": s.name,
                    "label_ja": s.label_ja,
                    "median_m": s.median_m,
                    "cv_pct": s.cv_pct,
                    "early_m": s.early_m,
                    "mid_m": s.mid_m,
                    "late_m": s.late_m,
                }
                for s in qc.segments
            ],
        }

    cfg_path = out_dir / "config_used.json"
    cfg_path.write_text(json.dumps(cfg_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    svg_paths = export_svgs(output, out_dir, output.config.svg)
    return {
        "svgs": [str(p) for p in svg_paths],
        "csvs": [str(ts_path), str(sum_path), *extra_csvs],
        "meta": [str(cfg_path)],
    }


def export_batch_summary(rows: list[dict[str, Any]], output_dir: Path | str) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "batch_summary.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")
    return out_path
