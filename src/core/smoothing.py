from __future__ import annotations

import numpy as np
from scipy.signal import butter, savgol_filter, sosfiltfilt

from src.models.config import SmoothingConfig


def _contiguous_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            start = i
            while i < n and mask[i]:
                i += 1
            runs.append((start, i))
        else:
            i += 1
    return runs


def _odd_window_frames(window_ms: float, fps: float, min_len: int) -> int:
    raw = max(min_len, int(round((window_ms / 1000.0) * fps)))
    if raw % 2 == 0:
        raw += 1
    return raw


def _smooth_1d_run(values: np.ndarray, fps: float, cfg: SmoothingConfig) -> np.ndarray:
    n = len(values)
    if n < 3 or cfg.method == "none":
        return values.copy()

    if cfg.method == "butterworth":
        nyq = 0.5 * fps
        cutoff = min(max(0.5, cfg.cutoff_hz), 0.48 * fps)
        if nyq <= 0 or cutoff >= nyq:
            return values.copy()
        sos = butter(cfg.order, cutoff / nyq, btype="low", output="sos")
        default_padlen = 3 * (2 * sos.shape[0] + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum()))
        padlen = min(default_padlen, n - 1)
        if n <= 4:
            return values.copy()
        return sosfiltfilt(sos, values, padlen=padlen)

    if cfg.method == "savgol":
        poly = max(1, cfg.polyorder)
        win = _odd_window_frames(cfg.window_ms, fps, min_len=poly + 2)
        if win > n:
            win = n if n % 2 == 1 else n - 1
        if win <= poly or win < 3:
            return values.copy()
        return savgol_filter(values, window_length=win, polyorder=poly, mode="interp")

    if cfg.method == "moving_average":
        win = _odd_window_frames(cfg.window_ms, fps, min_len=3)
        if win > n:
            win = n if n % 2 == 1 else n - 1
        if win < 3:
            return values.copy()
        half = win // 2
        padded = np.pad(values, (half, half), mode="edge")
        kernel = np.ones(win, dtype=np.float64) / float(win)
        return np.convolve(padded, kernel, mode="valid")

    raise ValueError(f"Unsupported smoothing method: {cfg.method}")


def smooth_trajectory(
    xy: np.ndarray,
    valid_mask: np.ndarray,
    fps: float,
    cfg: SmoothingConfig,
) -> np.ndarray:
    """Smooth (T, J, 2) real-space coordinates per contiguous valid segment."""
    out = np.full_like(xy, np.nan, dtype=np.float64)
    if cfg.method == "none":
        out[valid_mask] = xy[valid_mask]
        return out

    _, n_kp, n_dim = xy.shape
    for j in range(n_kp):
        mask_j = valid_mask[:, j] & np.isfinite(xy[:, j, 0]) & np.isfinite(xy[:, j, 1])
        for start, end in _contiguous_true_runs(mask_j):
            for d in range(n_dim):
                out[start:end, j, d] = _smooth_1d_run(xy[start:end, j, d], fps, cfg)
    return out


def smoothing_label(cfg: SmoothingConfig) -> str:
    if cfg.method == "butterworth":
        return f"Butterworth ({cfg.cutoff_hz:g} Hz)"
    if cfg.method == "savgol":
        return f"Savitzky-Golay ({cfg.window_ms:g} ms)"
    if cfg.method == "moving_average":
        return f"Moving Avg ({cfg.window_ms:g} ms)"
    return "Raw"


def compare_smoothers(
    xy: np.ndarray,
    valid_mask: np.ndarray,
    fps: float,
    configs: list[SmoothingConfig],
) -> dict[str, np.ndarray]:
    """Run multiple smoothing configurations on the same coordinates for comparison."""
    results: dict[str, np.ndarray] = {}
    for cfg in configs:
        results[smoothing_label(cfg)] = smooth_trajectory(xy, valid_mask, fps, cfg)
    return results
