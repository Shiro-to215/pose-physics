from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from src.bridge.api import WorkbenchBridge
from src.core.pipeline import AnalysisPipeline
from src.io.exporter import export_trial_outputs
from src.io.norm_loader import export_unified_norm_npz
from src.models.config import PipelineConfig, SmoothingConfig

SONY_TRIAL_1 = Path(r"c:\Users\R8SSH4班\Outputs\BONE\11-8-NSGY\踏切左-SONY\1")
SONY_HOMO = Path(r"c:\Users\R8SSH4班\Desktop\正規化ファイル\11-8-NSGY\踏切左\homography\homography_matrix.npy")
SONY_CALIB = Path(r"c:\Users\R8SSH4班\Desktop\正規化ファイル\11-8-NSGY\踏切左\calibration\calibration.npz")

GOPRO_TRIAL_1 = Path(r"c:\Users\R8SSH4班\Outputs\BONE\11-8-NSGY\助走-GoPro\1")
GOPRO_HOMO = Path(r"c:\Users\R8SSH4班\Desktop\正規化ファイル\11-8-NSGY\助走\homography\homography_matrix.npy")


@pytest.mark.skipif(not SONY_TRIAL_1.exists(), reason="Real SONY sample dataset not present")
def test_real_sony_trial1_and_unified_npz_roundtrip(tmp_path: Path) -> None:
    cfg = PipelineConfig.load_default()
    pipe = AnalysisPipeline()

    out_legacy = pipe.run_trial(SONY_TRIAL_1, SONY_HOMO, cfg)
    qc = out_legacy.trial.qc
    assert qc is not None
    assert qc.resolution_match is True
    assert qc.active_frame_count == 108
    assert qc.x_flipped is True

    # Mid-hip horizontal velocity should be positive (+X flipped) around 6-7.5 m/s
    vel_res = out_legacy.metrics["mid_hip_velocity"]
    vx_series = next(s for s in vel_res.series if s.key == "vx")
    sl = out_legacy.trial.active_slice
    med_vx = float(np.nanmedian(vx_series.values[sl]))
    assert 5.5 <= med_vx <= 8.5

    # Export unified .npz and re-run to verify identical coordinates
    unified_npz = tmp_path / "sony_unified.npz"
    export_unified_norm_npz(SONY_CALIB, SONY_HOMO, unified_npz)
    assert unified_npz.exists()

    out_unified = pipe.run_trial(SONY_TRIAL_1, unified_npz, cfg)
    assert np.allclose(out_legacy.trial.smooth_xy_m, out_unified.trial.smooth_xy_m, equal_nan=True)


@pytest.mark.skipif(not GOPRO_TRIAL_1.exists(), reason="Real GoPro sample dataset not present")
def test_real_gopro_trial1() -> None:
    cfg = PipelineConfig.load_default()
    pipe = AnalysisPipeline()

    out = pipe.run_trial(GOPRO_TRIAL_1, GOPRO_HOMO, cfg)
    qc = out.trial.qc
    assert qc is not None
    assert qc.resolution_match is True
    assert 239.0 < out.trial.fps < 240.5
    assert qc.x_flipped is True
    assert qc.edge_excluded_count > 0

    vel_res = out.metrics["mid_hip_velocity"]
    vx_series = next(s for s in vel_res.series if s.key == "vx")
    sl = out.trial.active_slice
    med_vx = float(np.nanmedian(vx_series.values[sl]))
    assert 6.5 <= med_vx <= 9.5


@pytest.mark.skipif(not (GOPRO_TRIAL_1.exists() and SONY_HOMO.exists()), reason="Real datasets not present")
def test_resolution_mismatch_rejected() -> None:
    cfg = PipelineConfig.load_default()
    pipe = AnalysisPipeline()
    with pytest.raises(ValueError, match="解像度不一致"):
        pipe.run_trial(GOPRO_TRIAL_1, SONY_HOMO, cfg)


@pytest.mark.skipif(not SONY_TRIAL_1.exists(), reason="Real SONY sample dataset not present")
def test_svg_and_csv_export_editable_text(tmp_path: Path) -> None:
    cfg = PipelineConfig.load_default()
    cfg.svg.layout = "both"
    cfg.svg.fonttype = "none"
    cfg.svg.comparison_filters = [
        SmoothingConfig(method="savgol", window_ms=45.0),
    ]

    pipe = AnalysisPipeline()
    out = pipe.run_trial(SONY_TRIAL_1, SONY_HOMO, cfg)
    exported = export_trial_outputs(out, tmp_path / "export_out")

    assert len(exported["svgs"]) >= 2
    assert any(p.endswith("_stacked.svg") for p in exported["svgs"])
    assert (tmp_path / "export_out" / "timeseries.csv").exists()
    assert (tmp_path / "export_out" / "summary.csv").exists()
    assert (tmp_path / "export_out" / "config_used.json").exists()

    for svg_file in exported["svgs"]:
        text = Path(svg_file).read_text(encoding="utf-8")
        root = ET.fromstring(text)
        assert root.tag.endswith("svg")
        # svg.fonttype='none' preserves editable <text> elements
        assert "<text " in text


@pytest.mark.skipif(not SONY_TRIAL_1.exists(), reason="Real SONY sample dataset not present")
def test_bridge_analyze_and_export_smoke(tmp_path: Path) -> None:
    bridge = WorkbenchBridge()
    cfg_dict = bridge.get_default_config()

    payload = bridge.analyze_trial(str(SONY_TRIAL_1), str(SONY_HOMO), cfg_dict)
    # Must serialize strictly with allow_nan=False (no NaN/Inf leaked)
    encoded = json.dumps(payload, allow_nan=False, ensure_ascii=False)
    assert len(encoded) > 1000
    assert payload["qc"]["resolution_match"] is True

    exp = bridge.export_trial(str(SONY_TRIAL_1), str(SONY_HOMO), cfg_dict, str(tmp_path))
    assert exp["ok"] is True
    assert len(exp["files"]["svgs"]) >= 2
