from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np

from src.core.pipeline import AnalysisPipeline
from src.io.exporter import export_trial_outputs
from src.io.norm_loader import export_unified_norm_npz
from src.io.pose_loader import resolve_video_inputs
from src.metrics.virtual_points import VIRTUAL_POINT_DEFS
from src.models.config import MetricSpec, PipelineConfig, SmoothingConfig, SvgExportConfig
from src.models.trial import PipelineOutput, PoseTrial, QualityReport


def _sanitize(obj: Any) -> Any:
    """Recursively convert numpy types and replace NaN/Inf with None for JSON RPC."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.ndarray):
        return [_sanitize(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return str(obj)


class WorkbenchBridge:
    """Typed RPC methods exposed to React frontend via window.pywebview.api."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.project_root = project_root or Path(__file__).resolve().parents[2]
        self.config_dir = self.project_root / "config"
        self.user_presets_dir = self.config_dir / "user_presets"
        self.smoothing_presets_dir = self.user_presets_dir / "smoothing"
        self.metrics_presets_dir = self.user_presets_dir / "metrics"
        self.default_outputs_dir = self.project_root / "outputs"
        self._window: Any = None
        self._pipeline = AnalysisPipeline()
        self._batch_lock = threading.Lock()
        self._batch_state: dict[str, Any] = {
            "running": False,
            "done": 0,
            "total": 0,
            "current_trial": "",
            "rows": [],
            "output_dir": "",
            "error": None,
        }

    def set_window(self, window: Any) -> None:
        self._window = window

    def bind_dom_events(self, window: Any | None = None) -> None:
        """Bind native pywebview drag-and-drop handlers to forward full local paths to JS."""
        from webview.dom import DOMEventHandler

        target_win = window or self._window
        if target_win is None:
            return

        def _attach() -> None:
            def _on_dragover(_event: Any) -> None:
                return None

            def _on_drop(event: Any) -> None:
                dt = event.get("dataTransfer") if isinstance(event, dict) else None
                files = dt.get("files", []) if isinstance(dt, dict) else []
                paths = [
                    str(f["pywebviewFullPath"])
                    for f in files
                    if isinstance(f, dict) and f.get("pywebviewFullPath")
                ]
                if paths:
                    js_payload = json.dumps({"paths": paths}, ensure_ascii=False)
                    target_win.evaluate_js(
                        f"window.dispatchEvent(new CustomEvent('pywebview-files-dropped', {{ detail: {js_payload} }}));"
                    )

            doc = target_win.dom.document
            doc.events.dragover += DOMEventHandler(_on_dragover, prevent_default=True)
            doc.events.drop += DOMEventHandler(_on_drop, prevent_default=True)

        target_win.events.loaded += _attach
        if target_win.events.loaded.is_set():
            _attach()

    # ---- Native file & folder dialogs ----

    def _open_dialog(self, dialog_type: Any, **kwargs: Any) -> str | None:
        if self._window is None:
            return None
        res = self._window.create_file_dialog(dialog_type, **kwargs)
        if not res:
            return None
        if isinstance(res, (list, tuple)):
            return str(res[0]) if res else None
        return str(res)

    def pick_pose_folder(self) -> str | None:
        import webview

        return self._open_dialog(webview.FileDialog.FOLDER)

    def pick_batch_root(self) -> str | None:
        import webview

        return self._open_dialog(webview.FileDialog.FOLDER)

    def pick_output_dir(self) -> str | None:
        import webview

        self.default_outputs_dir.mkdir(parents=True, exist_ok=True)
        return self._open_dialog(
            webview.FileDialog.FOLDER, directory=str(self.default_outputs_dir)
        )

    def pick_norm_file(self) -> str | None:
        import webview

        return self._open_dialog(
            webview.FileDialog.OPEN,
            allow_multiple=False,
            file_types=("正規化ファイル (*.npz;*.npy)", "All files (*.*)"),
        )

    def pick_calib_file(self) -> str | None:
        import webview

        return self._open_dialog(
            webview.FileDialog.OPEN,
            allow_multiple=False,
            file_types=("キャリブレーション (*.npz)", "All files (*.*)"),
        )

    def pick_save_npz_file(self) -> str | None:
        import webview

        return self._open_dialog(
            webview.FileDialog.SAVE,
            save_filename="camera_norm.npz",
            file_types=("統合正規化ファイル (*.npz)",),
        )

    # ---- Metadata & presets ----

    def get_skeleton_meta(self) -> dict[str, Any]:
        skel_path = self.config_dir / "skeleton_coco17.json"
        data = json.loads(skel_path.read_text(encoding="utf-8"))
        data["virtual_point_names"] = list(VIRTUAL_POINT_DEFS.keys())
        data["reference_axes"] = [
            {"name": "horizontal", "label_ja": "水平軸 (+X)"},
            {"name": "vertical", "label_ja": "鉛直軸 (+Y)"},
        ]
        return data

    def get_default_config(self) -> dict[str, Any]:
        return PipelineConfig.load_default(self.config_dir).to_dict()

    def get_default_output_dir(self) -> str:
        self.default_outputs_dir.mkdir(parents=True, exist_ok=True)
        return str(self.default_outputs_dir)

    def _sanitize_preset_name(self, name: str) -> str:
        safe_name = "".join(c for c in name.strip() if c not in r'\/:*?"<>|')
        if not safe_name or safe_name == "default":
            raise ValueError("有効なプリセット名を入力してください（default 以外）。")
        return safe_name

    def _list_scoped_presets(self, folder: Path) -> list[dict[str, str]]:
        presets = [{"name": "default", "label": "標準 (default)", "builtin": "true"}]
        if folder.is_dir():
            for p in sorted(folder.glob("*.json")):
                presets.append({"name": p.stem, "label": p.stem, "builtin": "false"})
        return presets

    def _save_scoped_preset(self, folder: Path, name: str, payload: dict[str, Any]) -> list[dict[str, str]]:
        safe_name = self._sanitize_preset_name(name)
        folder.mkdir(parents=True, exist_ok=True)
        out_path = folder / f"{safe_name}.json"
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return self._list_scoped_presets(folder)

    def _delete_scoped_preset(self, folder: Path, name: str) -> list[dict[str, str]]:
        safe_name = self._sanitize_preset_name(name)
        p = folder / f"{safe_name}.json"
        if p.exists():
            p.unlink()
        return self._list_scoped_presets(folder)

    def list_presets(self) -> list[dict[str, str]]:
        return self._list_scoped_presets(self.user_presets_dir)

    def save_preset(self, name: str, config_dict: dict[str, Any]) -> list[dict[str, str]]:
        safe_name = self._sanitize_preset_name(name)
        cfg = PipelineConfig.from_dict(config_dict)
        cfg.preset_name = safe_name
        return self._save_scoped_preset(self.user_presets_dir, safe_name, cfg.to_dict())

    def load_preset(self, name: str) -> dict[str, Any]:
        if name == "default":
            return self.get_default_config()
        p = self.user_presets_dir / f"{name}.json"
        if not p.exists():
            raise FileNotFoundError(f"プリセット '{name}' が見つかりません。")
        return PipelineConfig.from_dict(json.loads(p.read_text(encoding="utf-8"))).to_dict()

    # ---- Scoped Step 2 (Smoothing) & Step 3 (Metrics) presets ----

    def list_smoothing_presets(self) -> list[dict[str, str]]:
        return self._list_scoped_presets(self.smoothing_presets_dir)

    def save_smoothing_preset(self, name: str, payload: dict[str, Any]) -> list[dict[str, str]]:
        smoothing = SmoothingConfig.from_dict(payload.get("smoothing", {}))
        comp_filters = [
            SmoothingConfig.from_dict(c) for c in payload.get("comparison_filters", [])
        ]
        normalized = {
            "preset_name": self._sanitize_preset_name(name),
            "smoothing": PipelineConfig(smoothing=smoothing).to_dict()["smoothing"],
            "show_raw": bool(payload.get("show_raw", True)),
            "comparison_filters": [
                PipelineConfig(smoothing=c).to_dict()["smoothing"] for c in comp_filters
            ],
        }
        return self._save_scoped_preset(self.smoothing_presets_dir, name, normalized)

    def load_smoothing_preset(self, name: str) -> dict[str, Any]:
        if name == "default":
            cfg = PipelineConfig.load_default(self.config_dir).to_dict()
            return {
                "preset_name": "default",
                "smoothing": cfg["smoothing"],
                "show_raw": cfg["svg"]["show_raw"],
                "comparison_filters": cfg["svg"]["comparison_filters"],
            }
        p = self.smoothing_presets_dir / f"{name}.json"
        if not p.exists():
            raise FileNotFoundError(f"平滑化プリセット '{name}' が見つかりません。")
        raw = json.loads(p.read_text(encoding="utf-8"))
        smoothing = SmoothingConfig.from_dict(raw.get("smoothing", {}))
        comp_filters = [SmoothingConfig.from_dict(c) for c in raw.get("comparison_filters", [])]
        return {
            "preset_name": name,
            "smoothing": PipelineConfig(smoothing=smoothing).to_dict()["smoothing"],
            "show_raw": bool(raw.get("show_raw", True)),
            "comparison_filters": [
                PipelineConfig(smoothing=c).to_dict()["smoothing"] for c in comp_filters
            ],
        }

    def delete_smoothing_preset(self, name: str) -> list[dict[str, str]]:
        return self._delete_scoped_preset(self.smoothing_presets_dir, name)

    def list_metrics_presets(self) -> list[dict[str, str]]:
        return self._list_scoped_presets(self.metrics_presets_dir)

    def save_metrics_preset(self, name: str, payload: dict[str, Any]) -> list[dict[str, str]]:
        metrics = [MetricSpec.from_dict(m) for m in payload.get("metrics", [])]
        svg_cfg = SvgExportConfig.from_dict(payload.get("svg", {}))
        svg_dict = PipelineConfig(svg=svg_cfg).to_dict()["svg"]
        normalized = {
            "preset_name": self._sanitize_preset_name(name),
            "metrics": [PipelineConfig(metrics=metrics).to_dict()["metrics"]][0],
            "svg": {
                "layout": svg_dict["layout"],
                "style_preset": svg_dict["style_preset"],
                "fonttype": svg_dict["fonttype"],
                "show_interpolated_style": svg_dict["show_interpolated_style"],
            },
        }
        return self._save_scoped_preset(self.metrics_presets_dir, name, normalized)

    def load_metrics_preset(self, name: str) -> dict[str, Any]:
        if name == "default":
            cfg = PipelineConfig.load_default(self.config_dir).to_dict()
            return {
                "preset_name": "default",
                "metrics": cfg["metrics"],
                "svg": {
                    "layout": cfg["svg"]["layout"],
                    "style_preset": cfg["svg"]["style_preset"],
                    "fonttype": cfg["svg"]["fonttype"],
                    "show_interpolated_style": cfg["svg"]["show_interpolated_style"],
                },
            }
        p = self.metrics_presets_dir / f"{name}.json"
        if not p.exists():
            raise FileNotFoundError(f"物理量プリセット '{name}' が見つかりません。")
        raw = json.loads(p.read_text(encoding="utf-8"))
        metrics = [MetricSpec.from_dict(m) for m in raw.get("metrics", [])]
        svg_cfg = SvgExportConfig.from_dict(raw.get("svg", {}))
        svg_dict = PipelineConfig(svg=svg_cfg).to_dict()["svg"]
        return {
            "preset_name": name,
            "metrics": PipelineConfig(metrics=metrics).to_dict()["metrics"],
            "svg": {
                "layout": svg_dict["layout"],
                "style_preset": svg_dict["style_preset"],
                "fonttype": svg_dict["fonttype"],
                "show_interpolated_style": svg_dict["show_interpolated_style"],
            },
        }

    def delete_metrics_preset(self, name: str) -> list[dict[str, str]]:
        return self._delete_scoped_preset(self.metrics_presets_dir, name)

    # ---- Step 1 & Step 2 Helpers ----

    def resolve_video_paths(self, paths: list[str]) -> dict[str, Any]:
        return _sanitize(resolve_video_inputs(list(paths)))

    def inspect_normalization(
        self,
        pose_dir: str,
        norm_path: str,
        config_dict: dict[str, Any],
    ) -> dict[str, Any]:
        cfg = PipelineConfig.from_dict(config_dict)
        trial, _ = self._pipeline.inspect_normalization(pose_dir, norm_path, cfg)
        return _sanitize(
            {
                "trial_meta": self._serialize_trial_meta(trial),
                "qc": self._serialize_qc(trial.qc),
            }
        )

    def _resolve_point_label_ja(self, point_name: str) -> str:
        skel = self.get_skeleton_meta()
        kp_names: list[str] = skel.get("keypoint_names", [])
        kp_ja: list[str] = skel.get("keypoint_names_ja", [])
        if point_name in kp_names:
            return kp_ja[kp_names.index(point_name)]
        for vp in skel.get("virtual_points", []):
            if vp.get("name") == point_name:
                return str(vp.get("label_ja", point_name))
        return point_name

    def preview_smoothing(
        self,
        pose_dir: str,
        norm_path: str,
        config_dict: dict[str, Any],
        target_point: str = "mid_hip",
    ) -> dict[str, Any]:
        cfg = PipelineConfig.from_dict(config_dict)
        res = self._pipeline.preview_mid_hip_smoothing(
            pose_dir, norm_path, cfg, target_point=target_point
        )
        t: PoseTrial = res["trial"]
        return _sanitize(
            {
                "trial_meta": self._serialize_trial_meta(t),
                "target_point": target_point,
                "target_label_ja": self._resolve_point_label_ja(target_point),
                "time_axis_sec": t.time_axis_sec,
                "frames": list(range(int(t.raw_xy_px.shape[0]))),
                "interpolated_mask": res["interpolated_mask"],
                "raw": res["raw"],
                "primary": res["primary"],
                "comparisons": res["comparisons"],
                "residual_analysis": res["residual_analysis"],
                "qc": self._serialize_qc(t.qc),
            }
        )

    # ---- Unified NPZ utility ----

    def convert_to_unified_npz(
        self,
        calib_npz_path: str | None,
        homo_npy_path: str,
        output_npz_path: str,
    ) -> dict[str, Any]:
        out = export_unified_norm_npz(calib_npz_path or None, homo_npy_path, output_npz_path)
        return {"ok": True, "output_path": str(out)}

    # ---- Long Jump Event Detection ----

    def detect_long_jump_events(
        self,
        pose_dir: str,
        norm_path: str,
        config_dict: dict[str, Any],
        camera_role: str | None = None,
        step_method: str = "ankle_y_min",
    ) -> dict[str, Any]:
        cfg = PipelineConfig.from_dict(config_dict)
        role_val: Any = (
            camera_role if camera_role in ("approach", "takeoff", "flight") else None
        )
        ann = self._pipeline.detect_long_jump_events(
            pose_dir, norm_path, cfg, camera_role=role_val, step_method=step_method
        )
        return _sanitize(ann.to_dict())

    # ---- Single-trial analysis & export ----

    def analyze_trial(
        self,
        pose_dir: str,
        norm_path: str,
        config_dict: dict[str, Any],
        annotations: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cfg = PipelineConfig.from_dict(config_dict)
        output = self._pipeline.run_trial(pose_dir, norm_path, cfg, annotations=annotations)
        return self._serialize_output(output)

    def export_trial(
        self,
        pose_dir: str,
        norm_path: str,
        config_dict: dict[str, Any],
        output_dir: str | None = None,
        annotations: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cfg = PipelineConfig.from_dict(config_dict)
        output = self._pipeline.run_trial(pose_dir, norm_path, cfg, annotations=annotations)
        base_out = Path(output_dir) if output_dir else self.default_outputs_dir
        sub_name = f"{output.trial.camera_id}_{output.trial.trial_id}".strip("_") or output.trial.trial_id
        trial_out_dir = base_out / sub_name
        files = export_trial_outputs(output, trial_out_dir)
        return {"ok": True, "output_dir": str(trial_out_dir), "files": files}

    def _serialize_trial_meta(self, t: PoseTrial) -> dict[str, Any]:
        return {
            "trial_id": t.trial_id,
            "camera_id": t.camera_id,
            "session_id": t.session_id,
            "pose_dir": str(t.pose_dir),
            "fps": t.fps,
            "image_size": list(t.image_size),
            "total_frames": int(t.raw_xy_px.shape[0]),
            "active_start": int(t.active_slice.start),
            "active_end": int(t.active_slice.stop),
        }

    def _serialize_qc(self, qc: QualityReport | None) -> dict[str, Any] | None:
        if qc is None:
            return None
        return {
            "resolution_match": qc.resolution_match,
            "pose_image_size": list(qc.pose_image_size),
            "norm_image_size": list(qc.norm_image_size),
            "total_frames": qc.total_frames,
            "active_start_frame": qc.active_start_frame,
            "active_end_frame": qc.active_end_frame,
            "active_frame_count": qc.active_frame_count,
            "interpolation_ratio_pct": qc.interpolation_ratio_pct,
            "jump_outlier_count": qc.jump_outlier_count,
            "edge_excluded_count": qc.edge_excluded_count,
            "projective_w_min": qc.projective_w_min,
            "projective_w_max": qc.projective_w_max,
            "x_flipped": qc.x_flipped,
            "ground_y_offset_m": qc.ground_y_offset_m,
            "status": qc.status,
            "warnings": qc.warnings,
            "segments": [
                {
                    "name": seg.name,
                    "label_ja": seg.label_ja,
                    "median_m": seg.median_m,
                    "cv_pct": seg.cv_pct,
                    "early_m": seg.early_m,
                    "mid_m": seg.mid_m,
                    "late_m": seg.late_m,
                }
                for seg in qc.segments
            ],
        }

    def _serialize_output(self, output: PipelineOutput) -> dict[str, Any]:
        t = output.trial
        skel = self.get_skeleton_meta()

        a_start = t.active_slice.start
        a_end = t.active_slice.stop
        xy = t.smooth_xy_m
        act_xy = xy[a_start:a_end] if a_end > a_start else xy
        fin_x = act_xy[..., 0][np.isfinite(act_xy[..., 0])]
        fin_y = act_xy[..., 1][np.isfinite(act_xy[..., 1])]
        if fin_x.size > 0 and fin_y.size > 0:
            bounds = {
                "xmin": float(np.min(fin_x)) - 0.35,
                "xmax": float(np.max(fin_x)) + 0.35,
                "ymin": float(np.min(fin_y)) - 0.2,
                "ymax": float(np.max(fin_y)) + 0.3,
            }
        else:
            bounds = {"xmin": -1.0, "xmax": 2.0, "ymin": -0.2, "ymax": 2.0}

        metrics_payload = [
            {
                "spec_id": spec_id,
                "metric_type": mres.metric_type,
                "label": mres.label,
                "overlay_meta": mres.overlay_meta,
                "summary": mres.summary,
                "series": [
                    {
                        "key": s.key,
                        "label": s.label,
                        "unit": s.unit,
                        "values": s.values,
                        "raw_values": s.raw_values,
                        "interpolated_mask": s.interpolated_mask,
                        "comparison_values": s.comparison_values,
                    }
                    for s in mres.series
                ],
            }
            for spec_id, mres in output.metrics.items()
        ]

        payload = {
            "trial_meta": self._serialize_trial_meta(t),
            "time_axis_sec": t.time_axis_sec,
            "frames": list(range(int(t.raw_xy_px.shape[0]))),
            "stick_figure": {
                "xy_m": t.smooth_xy_m,
                "valid_mask": t.valid_mask,
                "interpolated_mask": t.interpolated_mask,
                "skeleton_edges": skel["skeleton_edges"],
                "bounds_m": bounds,
            },
            "metrics": metrics_payload,
            "qc": self._serialize_qc(t.qc),
            "annotations": output.annotations.to_dict() if output.annotations else None,
            "long_jump": output.long_jump,
        }
        return _sanitize(payload)

    # ---- Asynchronous batch execution ----

    def _launch_batch(
        self,
        runner: Any,
        norm_path: str,
        config_dict: dict[str, Any],
        out_path: Path,
    ) -> dict[str, Any]:
        with self._batch_lock:
            if self._batch_state["running"]:
                return {"started": False, "reason": "すでに一括処理が実行中です。"}
            self._batch_state = {
                "running": True,
                "done": 0,
                "total": 0,
                "current_trial": "",
                "rows": [],
                "output_dir": str(out_path),
                "error": None,
            }

        cfg = PipelineConfig.from_dict(config_dict)

        def _worker() -> None:
            def _progress(done: int, total: int, name: str) -> None:
                with self._batch_lock:
                    self._batch_state["done"] = done
                    self._batch_state["total"] = total
                    self._batch_state["current_trial"] = name

            try:
                rows = runner(norm_path=norm_path, config=cfg, output_dir=out_path, progress_cb=_progress)
                with self._batch_lock:
                    self._batch_state["rows"] = _sanitize(rows)
                    self._batch_state["running"] = False
            except Exception as exc:
                with self._batch_lock:
                    self._batch_state["error"] = str(exc)
                    self._batch_state["running"] = False

        threading.Thread(target=_worker, daemon=True).start()
        return {"started": True, "output_dir": str(out_path)}

    def start_batch(
        self,
        batch_root: str,
        norm_path: str,
        config_dict: dict[str, Any],
        output_dir: str | None = None,
    ) -> dict[str, Any]:
        out_path = Path(output_dir) if output_dir else (self.default_outputs_dir / f"batch_{Path(batch_root).name}")
        return self._launch_batch(
            lambda **kw: self._pipeline.run_batch(batch_root=batch_root, **kw),
            norm_path,
            config_dict,
            out_path,
        )

    def start_batch_videos(
        self,
        pose_dirs: list[str],
        norm_path: str,
        config_dict: dict[str, Any],
        output_dir: str | None = None,
        annotations_by_video: dict[str, dict[str, Any]] | None = None,
        default_camera_role: str | None = None,
    ) -> dict[str, Any]:
        out_path = Path(output_dir) if output_dir else (self.default_outputs_dir / "batch_videos")
        role_val: Any = (
            default_camera_role
            if default_camera_role in ("approach", "takeoff", "flight")
            else None
        )
        return self._launch_batch(
            lambda **kw: self._pipeline.run_batch_dirs(
                pose_dirs=list(pose_dirs),
                annotations_by_video=annotations_by_video,
                default_camera_role=role_val,
                **kw,
            ),
            norm_path,
            config_dict,
            out_path,
        )

    def get_batch_status(self) -> dict[str, Any]:
        with self._batch_lock:
            return dict(self._batch_state)
