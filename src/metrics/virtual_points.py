from __future__ import annotations

import numpy as np

from src.io.pose_loader import COCO17_NAMES

KP_INDEX = {name: i for i, name in enumerate(COCO17_NAMES)}

VIRTUAL_POINT_DEFS: dict[str, tuple[str, str]] = {
    "mid_hip": ("left_hip", "right_hip"),
    "mid_shoulder": ("left_shoulder", "right_shoulder"),
    "mid_ankle": ("left_ankle", "right_ankle"),
}

REFERENCE_AXES = {"horizontal", "vertical"}


class PointStore:
    """Unified accessor for COCO-17 keypoints and derived virtual points."""

    def __init__(
        self,
        xy_m: np.ndarray,
        valid_mask: np.ndarray,
        interpolated_mask: np.ndarray,
    ) -> None:
        self.xy_m = xy_m
        self.valid_mask = valid_mask
        self.interpolated_mask = interpolated_mask

    @staticmethod
    def is_reference_axis(name: str) -> bool:
        return name in REFERENCE_AXES

    def get(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (xy (T, 2), valid (T,), interpolated (T,)) for a keypoint or virtual point."""
        if name in KP_INDEX:
            idx = KP_INDEX[name]
            xy = self.xy_m[:, idx, :]
            valid = self.valid_mask[:, idx] & np.isfinite(xy[:, 0]) & np.isfinite(xy[:, 1])
            interp = self.interpolated_mask[:, idx]
            return xy, valid, interp

        if name in VIRTUAL_POINT_DEFS:
            left_name, right_name = VIRTUAL_POINT_DEFS[name]
            l_xy, l_val, l_int = self.get(left_name)
            r_xy, r_val, r_int = self.get(right_name)
            valid = l_val & r_val
            xy = np.full_like(l_xy, np.nan)
            xy[valid] = 0.5 * (l_xy[valid] + r_xy[valid])
            interp = valid & (l_int | r_int)
            return xy, valid, interp

        raise KeyError(f"Unknown point '{name}'. Available: COCO17 + {sorted(VIRTUAL_POINT_DEFS)}")
