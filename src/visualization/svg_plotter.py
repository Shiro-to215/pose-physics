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
        "Noto Sans JP",
        "Bahnschrift",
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


def _draw_event_lines(
    ax: plt.Axes,
    output: PipelineOutput,
    sl: slice,
    show_labels: bool = True,
) -> None:
    """Draw Long Jump event and step vertical markers inside the active/cropped slice."""
    ann = output.annotations
    if ann is None:
        return
    t_full = output.trial.time_axis_sec
    n = len(t_full)
    s_lo = sl.start or 0
    s_hi = (sl.stop or n) - 1
    if s_hi < s_lo:
        return

    ymin, ymax = ax.get_ylim()
    # Draw approach step markers lightly if present
    for idx, st in enumerate(ann.steps):
        if s_lo <= st.frame <= s_hi:
            tx = float(t_full[st.frame])
            ax.axvline(tx, color="#64748B", linestyle=":", linewidth=1.0, alpha=0.75, zorder=2)
            if show_labels:
                ax.text(
                    tx,
                    ymax,
                    f"S{idx + 1}({st.foot})",
                    fontsize=7.5,
                    color="#475569",
                    ha="center",
                    va="bottom",
                    clip_on=False,
                )

    for ev in ann.events:
        if s_lo <= ev.frame <= s_hi:
            tx = float(t_full[ev.frame])
            ax.axvline(tx, color="#D44C47", linestyle="--", linewidth=1.3, alpha=0.85, zorder=4)
            if show_labels:
                ax.text(
                    tx,
                    ymax,
                    ev.label,
                    fontsize=8.0,
                    fontweight="bold",
                    color="#D44C47",
                    ha="center",
                    va="bottom",
                    clip_on=False,
                )


def _render_metric_panel(
    ax: plt.Axes,
    t: np.ndarray,
    metric: MetricResult,
    cfg: SvgExportConfig,
    style: dict[str, Any],
    show_xlabel: bool,
    output: PipelineOutput | None = None,
    sl: slice | None = None,
    show_event_labels: bool = True,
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

    if output is not None and sl is not None:
        _draw_event_lines(ax, output, sl, show_labels=show_event_labels)

    if len(metric.series) > 1 or cfg.show_raw or metric.series[0].comparison_values:
        ax.legend(frameon=False, fontsize=style["legend_size"], loc="best")

    if show_xlabel:
        ax.set_xlabel("時間 [s]", fontsize=style["label_size"], color="#142233")


def _active_slice_for_plot(output: PipelineOutput) -> slice:
    n = len(output.trial.time_axis_sec)
    if output.annotations and output.annotations.crop_range is not None:
        cs, ce = output.annotations.crop_range
        cs_c = max(0, min(n, cs))
        ce_c = max(cs_c + 1, min(n, ce + 1))
        if ce_c > cs_c:
            return slice(cs_c, ce_c)
    sl = output.trial.active_slice
    if sl.stop > sl.start:
        return sl
    return slice(0, n)


def _export_approach_steps_svg(
    output: PipelineOutput,
    output_dir: Path,
    prefix: str,
    style: dict[str, Any],
) -> Path | None:
    lj = output.long_jump or {}
    rows = lj.get("step_rows") or []
    if len(rows) < 2:
        return None
    steps_x = np.array([r["step_index"] for r in rows], dtype=float)
    vx_mean = np.array([r["vx_mean_mps"] if r["vx_mean_mps"] is not None else np.nan for r in rows], dtype=float)
    vx_max = np.array([r["vx_max_mps"] if r["vx_max_mps"] is not None else np.nan for r in rows], dtype=float)
    vx_con = np.array([r["vx_at_contact_mps"] if r["vx_at_contact_mps"] is not None else np.nan for r in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(style["width_in"], style["panel_height_in"] + 0.5), facecolor="#FFFFFF")
    ax.bar(steps_x, np.nan_to_num(vx_mean, nan=0.0), width=0.52, color="#2383E2", alpha=0.28, label="区間平均 Vx")
    ax.plot(steps_x, vx_max, marker="o", color="#2383E2", linewidth=style["line_width"], label="区間最大 Vx")
    ax.plot(steps_x, vx_con, marker="s", linestyle="--", color="#D44C47", linewidth=max(1.2, style["line_width"] * 0.8), label="接地時 Vx")

    ax.set_xticks(steps_x)
    ax.set_xticklabels([f"{int(r['step_index'])}\n({r['foot']})" for r in rows], fontsize=style["tick_size"])
    ax.set_xlabel("助走ステップ", fontsize=style["label_size"], color="#142233")
    ax.set_ylabel("水平速度 Vx [m/s]", fontsize=style["label_size"], color="#142233")
    title_base = f"{output.trial.camera_id} {output.trial.trial_id}".strip()
    ax.set_title(f"{title_base} — 助走ステップ別 水平速度", fontsize=style["title_size"], color="#142233", loc="left", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color="#E4E9F0", linewidth=0.7)
    ax.legend(frameon=False, fontsize=style["legend_size"], loc="best")
    fig.tight_layout()
    out_path = output_dir / f"{prefix}_approach_steps.svg"
    fig.savefig(out_path, format="svg", facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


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
    title_base = f"{output.trial.camera_id} {output.trial.trial_id}".strip()
    saved_paths: list[Path] = []

    if svg_cfg.layout in ("individual", "both"):
        for metric in metrics_list:
            # Slice series to active/cropped range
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
            _render_metric_panel(
                ax,
                t,
                sliced_metric,
                svg_cfg,
                style,
                show_xlabel=True,
                output=output,
                sl=sl,
                show_event_labels=True,
            )
            ax.set_title(
                f"{title_base} — {metric.label}",
                fontsize=style["title_size"],
                color="#142233",
                pad=18,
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
                output=output,
                sl=sl,
                show_event_labels=(i == 0),
            )
            if i == 0:
                ax.set_title(
                    title_base,
                    fontsize=style["title_size"],
                    color="#142233",
                    pad=18,
                    loc="left",
                )
        fig.tight_layout()
        out_path = output_dir / f"{prefix}_stacked.svg"
        fig.savefig(out_path, format="svg", facecolor="#FFFFFF")
        plt.close(fig)
        saved_paths.append(out_path)

    step_svg = _export_approach_steps_svg(output, output_dir, prefix, style)
    if step_svg is not None:
        saved_paths.append(step_svg)

    return saved_paths
