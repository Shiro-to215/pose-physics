from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.models.config import SvgExportConfig  # noqa: E402
from src.models.trial import MetricResult, MetricSeries, PipelineOutput  # noqa: E402

SERIES_COLORS = ["#1652C5", "#C24628", "#1D7854", "#6E56CF"]
COMP_COLORS = ["#0D9488", "#D97706", "#7C3AED"]

STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "poster": {
        "width_in": 8.5,
        "panel_height_in": 3.0,
        "title_size": 14,
        "label_size": 12.5,
        "tick_size": 10.5,
        "legend_size": 10,
        "line_width": 2.2,
    },
    "paper": {
        "width_in": 6.5,
        "panel_height_in": 2.3,
        "title_size": 11,
        "label_size": 10,
        "tick_size": 8.5,
        "legend_size": 8.5,
        "line_width": 1.5,
    },
}


def _configure_matplotlib(cfg: SvgExportConfig) -> dict[str, Any]:
    plt.rcParams["svg.fonttype"] = cfg.fonttype
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [
        "BIZ UDPGothic",
        "Yu Gothic",
        "Meiryo",
        "MS Gothic",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    return STYLE_PRESETS.get(cfg.style_preset, STYLE_PRESETS["poster"])


def _true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            s = i
            while i < n and mask[i]:
                i += 1
            runs.append((s, i))
        else:
            i += 1
    return runs


def _plot_series_on_axis(
    ax: plt.Axes,
    t: np.ndarray,
    series: MetricSeries,
    color: str,
    cfg: SvgExportConfig,
    style: dict[str, Any],
    show_interp_shading: bool = True,
) -> None:
    lw = style["line_width"]
    y = series.values
    raw = series.raw_values
    interp = series.interpolated_mask

    if cfg.show_raw and raw is not None and np.any(np.isfinite(raw)):
        ax.plot(
            t,
            raw,
            color="#94A3B8",
            linewidth=max(0.9, lw * 0.5),
            alpha=0.5,
            label=f"{series.label} (生データ)",
            zorder=1,
        )

    for idx_c, (cname, cvals) in enumerate(series.comparison_values.items()):
        c_col = COMP_COLORS[idx_c % len(COMP_COLORS)]
        ax.plot(
            t,
            cvals,
            color=c_col,
            linewidth=max(1.1, lw * 0.78),
            linestyle="-.",
            alpha=0.85,
            label=f"{series.label} [{cname}]",
            zorder=2,
        )

    if cfg.show_interpolated_style and np.any(interp):
        if show_interp_shading:
            for s, e in _true_runs(interp):
                t_start = t[max(0, s - 1)]
                t_end = t[min(len(t) - 1, e)]
                ax.axvspan(t_start, t_end, color="#FDE8E1", alpha=0.45, zorder=0)

        solid_y = np.where(~interp, y, np.nan)
        ax.plot(t, solid_y, color=color, linewidth=lw, linestyle="-", label=series.label, zorder=3)

        # Connect interpolated runs smoothly with 1-sample overlap
        dashed_y = np.full_like(y, np.nan)
        for s, e in _true_runs(interp):
            lo = max(0, s - 1)
            hi = min(len(y), e + 1)
            dashed_y[lo:hi] = y[lo:hi]
        ax.plot(
            t,
            dashed_y,
            color=color,
            linewidth=lw,
            linestyle="--",
            alpha=0.85,
            label=f"{series.label} (補間区間)",
            zorder=3,
        )
    else:
        ax.plot(t, y, color=color, linewidth=lw, linestyle="-", label=series.label, zorder=3)


def _render_metric_panel(
    ax: plt.Axes,
    t: np.ndarray,
    metric: MetricResult,
    cfg: SvgExportConfig,
    style: dict[str, Any],
    show_xlabel: bool,
) -> None:
    for idx, s in enumerate(metric.series):
        color = SERIES_COLORS[idx % len(SERIES_COLORS)]
        _plot_series_on_axis(
            ax,
            t,
            s,
            color=color,
            cfg=cfg,
            style=style,
            show_interp_shading=(idx == 0),
        )

    units = list(dict.fromkeys(s.unit for s in metric.series))
    unit_str = ", ".join(units)
    ax.set_ylabel(f"{metric.label} [{unit_str}]", fontsize=style["label_size"], color="#142233")
    ax.tick_params(labelsize=style["tick_size"], colors="#142233")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.grid(True, which="major", color="#E4E9F0", linewidth=0.7)

    if len(metric.series) > 1 or cfg.show_raw or metric.series[0].comparison_values:
        ax.legend(frameon=False, fontsize=style["legend_size"], loc="best")

    if show_xlabel:
        ax.set_xlabel("時間 [s]", fontsize=style["label_size"], color="#142233")


def _active_slice_for_plot(output: PipelineOutput) -> slice:
    sl = output.trial.active_slice
    if sl.stop > sl.start:
        return sl
    return slice(0, len(output.trial.time_axis_sec))


def export_svgs(
    output: PipelineOutput,
    output_dir: Path,
    cfg: SvgExportConfig | None = None,
) -> list[Path]:
    """Render publication-ready individual and/or stacked SVGs."""
    svg_cfg = cfg or output.config.svg
    style = _configure_matplotlib(svg_cfg)
    output_dir.mkdir(parents=True, exist_ok=True)

    sl = _active_slice_for_plot(output)
    t_full = output.trial.time_axis_sec
    t = t_full[sl]
    if len(t) == 0:
        return []

    metrics_list = list(output.metrics.values())
    if not metrics_list:
        return []

    prefix = f"{output.trial.camera_id}_{output.trial.trial_id}".strip("_") or output.trial.trial_id
    saved_paths: list[Path] = []

    if svg_cfg.layout in ("individual", "both"):
        for metric in metrics_list:
            # Slice series to active range
            sliced_metric = MetricResult(
                spec_id=metric.spec_id,
                metric_type=metric.metric_type,
                label=metric.label,
                series=[
                    MetricSeries(
                        key=s.key,
                        label=s.label,
                        unit=s.unit,
                        values=s.values[sl],
                        raw_values=s.raw_values[sl],
                        interpolated_mask=s.interpolated_mask[sl],
                        comparison_values={k: v[sl] for k, v in s.comparison_values.items()},
                    )
                    for s in metric.series
                ],
                summary=metric.summary,
                overlay_meta=metric.overlay_meta,
            )
            fig, ax = plt.subplots(
                figsize=(style["width_in"], style["panel_height_in"] + 0.4),
                facecolor="#FFFFFF",
            )
            _render_metric_panel(ax, t, sliced_metric, svg_cfg, style, show_xlabel=True)
            ax.set_title(
                f"{output.trial.camera_id} 試技{output.trial.trial_id} — {metric.label}",
                fontsize=style["title_size"],
                color="#142233",
                pad=10,
                loc="left",
            )
            fig.tight_layout()
            out_path = output_dir / f"{prefix}_{metric.spec_id}.svg"
            fig.savefig(out_path, format="svg", facecolor="#FFFFFF")
            plt.close(fig)
            saved_paths.append(out_path)

    if svg_cfg.layout in ("stacked", "both"):
        n_panels = len(metrics_list)
        fig_h = max(3.2, n_panels * style["panel_height_in"] + 0.7)
        fig, axes = plt.subplots(
            nrows=n_panels,
            ncols=1,
            sharex=True,
            figsize=(style["width_in"], fig_h),
            facecolor="#FFFFFF",
            squeeze=False,
        )
        for i, metric in enumerate(metrics_list):
            sliced_metric = MetricResult(
                spec_id=metric.spec_id,
                metric_type=metric.metric_type,
                label=metric.label,
                series=[
                    MetricSeries(
                        key=s.key,
                        label=s.label,
                        unit=s.unit,
                        values=s.values[sl],
                        raw_values=s.raw_values[sl],
                        interpolated_mask=s.interpolated_mask[sl],
                        comparison_values={k: v[sl] for k, v in s.comparison_values.items()},
                    )
                    for s in metric.series
                ],
                summary=metric.summary,
                overlay_meta=metric.overlay_meta,
            )
            ax = axes[i, 0]
            _render_metric_panel(
                ax,
                t,
                sliced_metric,
                svg_cfg,
                style,
                show_xlabel=(i == n_panels - 1),
            )
            if i == 0:
                ax.set_title(
                    f"{output.trial.camera_id} 試技{output.trial.trial_id}",
                    fontsize=style["title_size"],
                    color="#142233",
                    pad=10,
                    loc="left",
                )
        fig.tight_layout()
        out_path = output_dir / f"{prefix}_stacked.svg"
        fig.savefig(out_path, format="svg", facecolor="#FFFFFF")
        plt.close(fig)
        saved_paths.append(out_path)

    return saved_paths
