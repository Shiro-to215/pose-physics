from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.models.trial import NormalizationModel


def _parse_distortion(arr: np.ndarray) -> np.ndarray:
    flat = np.asarray(arr, dtype=np.float64).reshape(1, -1)
    if flat.shape[1] < 4:
        raise ValueError(f"Expected >= 4 distortion coefficients, got shape {arr.shape}")
    return flat


def _load_from_npz(path: Path) -> NormalizationModel:
    with np.load(path, allow_pickle=True) as data:
        keys = set(data.files)
        required = {"camera_matrix", "distortion_coefficients", "homography_matrix", "image_size"}
        missing = required - keys
        if missing:
            raise ValueError(
                f"Unified normalization .npz '{path.name}' is missing required keys: {sorted(missing)}"
            )

        K = np.asarray(data["camera_matrix"], dtype=np.float64).reshape(3, 3)
        P_undist = (
            np.asarray(data["undistort_camera_matrix"], dtype=np.float64).reshape(3, 3)
            if "undistort_camera_matrix" in keys
            else K.copy()
        )
        dist = _parse_distortion(data["distortion_coefficients"])
        H = np.asarray(data["homography_matrix"], dtype=np.float64).reshape(3, 3)
        img_sz = np.asarray(data["image_size"], dtype=np.int64).ravel()
        if img_sz.size != 2:
            raise ValueError(f"Expected image_size length 2, got {img_sz}")

        plane_size_m: tuple[float, float] | None = None
        if "plane_size_m" in keys:
            ps = np.asarray(data["plane_size_m"], dtype=np.float64).ravel()
            if ps.size == 2:
                plane_size_m = (float(ps[0]), float(ps[1]))

        schema_ver = str(data["schema_version"].item()) if "schema_version" in keys else "1.0"
        coord_sys = (
            str(data["coordinate_system"].item())
            if "coordinate_system" in keys
            else "vertical_plane_m_origin_left_bottom_y_up"
        )
        rmse = float(data["calib_rmse_px"].item()) if "calib_rmse_px" in keys else None

        meta: dict[str, Any] = {}
        if "metadata_json" in keys:
            raw_meta = data["metadata_json"].item()
            if isinstance(raw_meta, (bytes, bytearray)):
                raw_meta = raw_meta.decode("utf-8")
            if raw_meta:
                meta = json.loads(str(raw_meta))

        return NormalizationModel(
            schema_version=schema_ver,
            camera_matrix=K,
            undistort_camera_matrix=P_undist,
            distortion_coefficients=dist,
            homography_matrix=H,
            image_size=(int(img_sz[0]), int(img_sz[1])),
            plane_size_m=plane_size_m,
            coordinate_system=coord_sys,
            calib_rmse_px=rmse,
            source_path=path,
            metadata=meta,
        )


def _load_from_legacy_npy(path: Path) -> NormalizationModel:
    arr = np.load(path, allow_pickle=True)
    if arr.dtype.names and "homography_matrix" in arr.dtype.names and "metadata_json" in arr.dtype.names:
        H = np.asarray(arr["homography_matrix"], dtype=np.float64).reshape(3, 3)
        meta_raw = str(arr["metadata_json"].item() if arr.ndim == 0 else arr["metadata_json"][0])
        meta = json.loads(meta_raw)
    elif arr.ndim == 0 and isinstance(arr.item(), dict):
        item = arr.item()
        H = np.asarray(item["homography_matrix"], dtype=np.float64).reshape(3, 3)
        meta = json.loads(item["metadata_json"]) if isinstance(item.get("metadata_json"), str) else dict(item)
    else:
        raise ValueError(
            f"Unsupported .npy homography layout in '{path}'. Expected structured array with "
            "'homography_matrix' and 'metadata_json', or unified .npz."
        )

    if "calibration_camera_matrix" in meta:
        K = np.asarray(meta["calibration_camera_matrix"], dtype=np.float64).reshape(3, 3)
    elif "camera_matrix" in meta:
        K = np.asarray(meta["camera_matrix"], dtype=np.float64).reshape(3, 3)
    else:
        raise ValueError(f"Camera matrix missing from metadata_json in '{path}'")

    P_undist = np.asarray(meta.get("camera_matrix", K), dtype=np.float64).reshape(3, 3)

    if "distortion_coefficients_k1_k2_p1_p2_k3" in meta:
        dist = _parse_distortion(np.asarray(meta["distortion_coefficients_k1_k2_p1_p2_k3"]))
    elif "distortion_coefficients" in meta:
        dist = _parse_distortion(np.asarray(meta["distortion_coefficients"]))
    else:
        raise ValueError(f"Distortion coefficients missing from metadata_json in '{path}'")

    img_sz = meta.get("image_size") or meta.get("calibration_image_size")
    if not img_sz or len(img_sz) != 2:
        raise ValueError(f"image_size missing from metadata_json in '{path}'")

    plane_size_m: tuple[float, float] | None = None
    if "plane_width_m" in meta and "plane_height_m" in meta:
        plane_size_m = (float(meta["plane_width_m"]), float(meta["plane_height_m"]))

    rmse: float | None = None
    sibling_calib = path.parent.parent / "calibration" / "calibration.npz"
    if sibling_calib.exists():
        try:
            with np.load(sibling_calib, allow_pickle=True) as cdata:
                if "rmse" in cdata:
                    rmse = float(cdata["rmse"].item())
        except Exception:
            pass

    return NormalizationModel(
        schema_version=str(meta.get("format", "homography_with_metadata_v1")),
        camera_matrix=K,
        undistort_camera_matrix=P_undist,
        distortion_coefficients=dist,
        homography_matrix=H,
        image_size=(int(img_sz[0]), int(img_sz[1])),
        plane_size_m=plane_size_m,
        coordinate_system=str(meta.get("coordinate_system", "vertical_plane, meters; origin=left_bottom")),
        calib_rmse_px=rmse,
        source_path=path,
        metadata=meta,
    )


def load_normalization(path: Path | str) -> NormalizationModel:
    """Load unified camera_norm .npz or legacy homography_matrix.npy."""
    norm_path = Path(path)
    if not norm_path.exists():
        raise FileNotFoundError(f"Normalization file not found: {norm_path}")

    suffix = norm_path.suffix.lower()
    if suffix == ".npz":
        return _load_from_npz(norm_path)
    if suffix == ".npy":
        return _load_from_legacy_npy(norm_path)
    raise ValueError(f"Unsupported normalization file extension '{suffix}'. Use .npz or .npy.")


def export_unified_norm_npz(
    calib_npz_path: Path | str | None,
    homo_npy_path: Path | str,
    output_npz_path: Path | str,
) -> Path:
    """Combine calibration.npz (optional) and homography_matrix.npy into unified camera_norm_v1 .npz."""
    model = load_normalization(homo_npy_path)
    rmse = model.calib_rmse_px

    if calib_npz_path:
        cpath = Path(calib_npz_path)
        if not cpath.exists():
            raise FileNotFoundError(f"Calibration .npz not found: {cpath}")
        with np.load(cpath, allow_pickle=True) as cdata:
            c_K = np.asarray(cdata["camera_matrix"], dtype=np.float64).reshape(3, 3)
            c_dist = _parse_distortion(cdata["distortion_coefficients"])
            c_size = tuple(int(v) for v in np.asarray(cdata["image_size"]).ravel()[:2])
            if c_size != model.image_size:
                raise ValueError(
                    f"Image size mismatch between calibration.npz {c_size} and homography {model.image_size}."
                )
            if not np.allclose(c_K, model.camera_matrix, atol=1e-3):
                raise ValueError(
                    "camera_matrix in calibration.npz does not match homography metadata."
                )
            if "rmse" in cdata:
                rmse = float(cdata["rmse"].item())
            model.camera_matrix = c_K
            model.distortion_coefficients = c_dist

    out_path = Path(output_npz_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs: dict[str, Any] = {
        "schema_version": np.array("1.0"),
        "camera_matrix": model.camera_matrix,
        "undistort_camera_matrix": model.undistort_camera_matrix,
        "distortion_coefficients": model.distortion_coefficients,
        "homography_matrix": model.homography_matrix,
        "image_size": np.array(model.image_size, dtype=np.int32),
        "coordinate_system": np.array(model.coordinate_system),
        "metadata_json": np.array(json.dumps(model.metadata, ensure_ascii=False)),
    }
    if model.plane_size_m is not None:
        save_kwargs["plane_size_m"] = np.array(model.plane_size_m, dtype=np.float64)
    if rmse is not None:
        save_kwargs["calib_rmse_px"] = np.array(rmse, dtype=np.float64)

    np.savez(out_path, **save_kwargs)
    return out_path
