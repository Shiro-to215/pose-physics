import React, { useMemo, useState } from "react";
import { computeNiceAxis, formatNiceTick } from "../utils/niceTicks";
import type {
  AnalysisResponse,
  MetricResultPayload,
  MetricSeriesPayload,
  SvgExportConfig,
  TrialAnnotations,
} from "../types/api";

interface WaveformPanelProps {
  analysis: AnalysisResponse | null;
  loading: boolean;
  error: string | null;
  cursorFrame: number;
  onCursorFrameChange: (frame: number) => void;
  highlightedMetricId: string | null;
  onSelectHighlight: (id: string) => void;
  svgConfig: SvgExportConfig;
  annotations?: TrialAnnotations | null;
}

const SERIES_COLORS = ["#2383E2", "#D44C47", "#0F7B6C", "#6E56CF"];
const COMP_COLORS = ["#0F7B6C", "#D97706", "#7C3AED"];

function buildPolylineSegments(
  times: number[],
  vals: (number | null)[],
  toX: (t: number) => number,
  toY: (v: number) => number,
  maskOnlyInterp?: boolean,
  interpMask?: boolean[]
): string[] {
  const paths: string[] = [];
  let current: string[] = [];

  for (let i = 0; i < times.length; i++) {
    const v = vals[i];
    const isInterp = interpMask ? interpMask[i] : false;
    const include =
      v !== null &&
      Number.isFinite(v) &&
      (maskOnlyInterp === undefined ||
        (maskOnlyInterp ? isInterp : !isInterp));

    if (include) {
      current.push(`${toX(times[i]).toFixed(1)},${toY(v as number).toFixed(1)}`);
    } else {
      // Connect boundary sample for dashed interpolated segments
      if (maskOnlyInterp && interpMask && i > 0 && interpMask[i - 1] && v !== null) {
        current.push(`${toX(times[i]).toFixed(1)},${toY(v).toFixed(1)}`);
      }
      if (current.length >= 2) {
        paths.push(current.join(" "));
      }
      current = [];
      if (maskOnlyInterp && interpMask && i + 1 < times.length && interpMask[i + 1] && v !== null) {
        current.push(`${toX(times[i]).toFixed(1)},${toY(v).toFixed(1)}`);
      }
    }
  }
  if (current.length >= 2) {
    paths.push(current.join(" "));
  }
  return paths;
}

interface SinglePlotSvgProps {
  metric: MetricResultPayload;
  times: number[];
  frames: number[];
  cursorFrame: number;
  onCursorFrameChange: (frame: number) => void;
  showRaw: boolean;
  showInterpStyle: boolean;
  highlighted: boolean;
  onClickPanel: () => void;
  annotations?: TrialAnnotations | null;
}

const SinglePlotSvg: React.FC<SinglePlotSvgProps> = ({
  metric,
  times,
  frames,
  cursorFrame,
  onCursorFrameChange,
  showRaw,
  showInterpStyle,
  highlighted,
  onClickPanel,
  annotations,
}) => {
  const W = 740;
  const H = 205;
  const padL = 54;
  const padR = 16;
  const padT = 20;
  const padB = 28;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const { tMin, tMax, yAxis, xAxis } = useMemo(() => {
    const t0 = times[0] ?? 0;
    const t1 = times[times.length - 1] ?? 1;
    let mn = Infinity;
    let mx = -Infinity;
    for (const s of metric.series) {
      for (const v of s.values) {
        if (v !== null && Number.isFinite(v)) {
          if (v < mn) mn = v;
          if (v > mx) mx = v;
        }
      }
      if (showRaw) {
        for (const v of s.raw_values) {
          if (v !== null && Number.isFinite(v)) {
            if (v < mn) mn = v;
            if (v > mx) mx = v;
          }
        }
      }
    }
    if (!Number.isFinite(mn) || !Number.isFinite(mx)) {
      mn = 0;
      mx = 1;
    }
    const yAx = computeNiceAxis(mn, mx, {
      targetTicks: 5,
      includeZeroIfNear: true,
      isTime: false,
    });
    const tEnd = t1 > t0 ? t1 : t0 + 1;
    const xAx = computeNiceAxis(t0, tEnd, {
      targetTicks: 6,
      includeZeroIfNear: false,
      isTime: true,
    });
    return {
      tMin: t0,
      tMax: tEnd,
      yAxis: yAx,
      xAxis: xAx,
    };
  }, [times, metric, showRaw]);

  const yMin = yAxis.min;
  const yMax = yAxis.max;
  const toX = (t: number) => padL + ((t - tMin) / (tMax - tMin)) * plotW;
  const toY = (v: number) => padT + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

  const handlePointer = (e: React.PointerEvent<SVGSVGElement>) => {
    if (e.type === "pointermove" && e.buttons !== 1) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * W;
    const clamped = Math.min(Math.max(relX, padL), W - padR);
    const ratio = (clamped - padL) / plotW;
    const targetTime = tMin + ratio * (tMax - tMin);
    let bestIdx = 0;
    let bestDist = Infinity;
    for (let i = 0; i < times.length; i++) {
      const d = Math.abs(times[i] - targetTime);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }
    onCursorFrameChange(frames[bestIdx]);
  };

  const yTicks = yAxis.ticks;
  const xTicks = xAxis.ticks.filter((xv) => xv >= tMin - 1e-9 && xv <= tMax + 1e-9);

  // Interpolated shaded bands (from first series)
  const interpBands: [number, number][] = [];
  if (showInterpStyle && metric.series[0]) {
    const m = metric.series[0].interpolated_mask;
    let i = 0;
    while (i < m.length) {
      if (m[i]) {
        const s = i;
        while (i < m.length && m[i]) i++;
        interpBands.push([times[Math.max(0, s - 1)], times[Math.min(times.length - 1, i)]]);
      } else {
        i++;
      }
    }
  }

  const cursorLocalIdx = frames.indexOf(cursorFrame);
  const cursorX =
    cursorLocalIdx >= 0 ? toX(times[cursorLocalIdx]) : null;

  const units = Array.from(new Set(metric.series.map((s) => s.unit))).join(", ");

  return (
    <div
      className={`plot-panel ${highlighted ? "highlighted" : ""}`}
      onClick={onClickPanel}
    >
      <div className="plot-panel-header">
        <div className="plot-panel-title">
          {metric.label} [{units}]
        </div>
        <div className="plot-panel-stats num">
          {metric.series.map((s, idx) => {
            const val = cursorLocalIdx >= 0 ? s.values[cursorLocalIdx] : null;
            return (
              <span key={s.key} style={{ marginLeft: 10 }}>
                <span
                  style={{
                    display: "inline-block",
                    width: 8,
                    height: 8,
                    borderRadius: 2,
                    background: SERIES_COLORS[idx % SERIES_COLORS.length],
                    marginRight: 4,
                  }}
                />
                {metric.series.length > 1 ? `${s.key}: ` : ""}
                {val !== null ? val.toFixed(2) : "-"} {s.unit}
              </span>
            );
          })}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        width="100%"
        style={{ display: "block", userSelect: "none", touchAction: "none" }}
        onPointerDown={handlePointer}
        onPointerMove={handlePointer}
      >
        {/* Interpolated vertical bands */}
        {interpBands.map(([ts, te], idx) => (
          <rect
            key={idx}
            x={toX(ts)}
            y={padT}
            width={Math.max(2, toX(te) - toX(ts))}
            height={plotH}
            fill="#FDEBEC"
            opacity={0.7}
          />
        ))}

        {/* Grid & ticks */}
        {yTicks.map((yv, i) => {
          const isZero = Math.abs(yv) < 1e-9;
          return (
            <g key={`yt-${i}`}>
              <line
                x1={padL}
                y1={toY(yv)}
                x2={W - padR}
                y2={toY(yv)}
                stroke={isZero ? "#64748B" : "#EFEFED"}
                strokeWidth={isZero ? 1.4 : 1}
              />
              <text
                x={padL - 6}
                y={toY(yv) + 3.5}
                textAnchor="end"
                fontSize={10.5}
                fontWeight={isZero ? 700 : 400}
                fill={isZero ? "#374151" : "#787774"}
                className="num"
              >
                {formatNiceTick(yv, yAxis.step)}
              </text>
            </g>
          );
        })}

        {xTicks.map((xv, i) => (
          <g key={`xt-${i}`}>
            <line
              x1={toX(xv)}
              y1={padT}
              x2={toX(xv)}
              y2={padT + plotH}
              stroke="#F4F4F2"
              strokeWidth={1}
            />
            <text
              x={toX(xv)}
              y={H - 8}
              textAnchor="middle"
              fontSize={10.5}
              fill="#787774"
              className="num"
            >
              {formatNiceTick(xv, xAxis.step)}s
            </text>
          </g>
        ))}

        {/* Axes lines */}
        <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#C7C6C0" strokeWidth={1} />
        <line
          x1={padL}
          y1={padT + plotH}
          x2={W - padR}
          y2={padT + plotH}
          stroke="#C7C6C0"
          strokeWidth={1}
        />

        {/* Data curves */}
        {metric.series.map((s: MetricSeriesPayload, idx: number) => {
          const color = SERIES_COLORS[idx % SERIES_COLORS.length];
          const rawSegs = showRaw
            ? buildPolylineSegments(times, s.raw_values, toX, toY)
            : [];
          const solidSegs = showInterpStyle
            ? buildPolylineSegments(times, s.values, toX, toY, false, s.interpolated_mask)
            : buildPolylineSegments(times, s.values, toX, toY);
          const dashedSegs = showInterpStyle
            ? buildPolylineSegments(times, s.values, toX, toY, true, s.interpolated_mask)
            : [];

          return (
            <g key={s.key}>
              {rawSegs.map((pts, k) => (
                <polyline
                  key={`raw-${k}`}
                  fill="none"
                  stroke="#94A3B8"
                  strokeOpacity={0.5}
                  strokeWidth={1.1}
                  points={pts}
                />
              ))}

              {Object.entries(s.comparison_values).map(([cname, cvals], cIdx) =>
                buildPolylineSegments(times, cvals, toX, toY).map((pts, k) => (
                  <polyline
                    key={`cmp-${cname}-${k}`}
                    fill="none"
                    stroke={COMP_COLORS[cIdx % COMP_COLORS.length]}
                    strokeWidth={1.5}
                    strokeDasharray="5 3 1.5 3"
                    points={pts}
                  />
                ))
              )}

              {solidSegs.map((pts, k) => (
                <polyline
                  key={`sol-${k}`}
                  fill="none"
                  stroke={color}
                  strokeWidth={2}
                  points={pts}
                />
              ))}

              {dashedSegs.map((pts, k) => (
                <polyline
                  key={`dsh-${k}`}
                  fill="none"
                  stroke={color}
                  strokeWidth={2}
                  strokeDasharray="4 3"
                  points={pts}
                />
              ))}
            </g>
          );
        })}

        {/* Event & step vertical markers */}
        {annotations?.steps.map((st, idx) => {
          const localIdx = frames.indexOf(st.frame);
          if (localIdx < 0) return null;
          const sx = toX(times[localIdx]);
          return (
            <g key={`st-${st.frame}-${idx}`}>
              <line
                x1={sx}
                y1={padT}
                x2={sx}
                y2={padT + plotH}
                stroke="#64748B"
                strokeWidth={1.1}
                strokeDasharray="2 3"
              />
              <text
                x={sx}
                y={padT - 5}
                textAnchor="middle"
                fontSize={9.5}
                fill="#64748B"
                className="num"
              >
                S{idx + 1}({st.foot})
              </text>
            </g>
          );
        })}

        {annotations?.events.map((ev) => {
          const localIdx = frames.indexOf(ev.frame);
          if (localIdx < 0) return null;
          const ex = toX(times[localIdx]);
          return (
            <g key={`ev-${ev.key}`}>
              <line
                x1={ex}
                y1={padT}
                x2={ex}
                y2={padT + plotH}
                stroke="#0F7B6C"
                strokeWidth={1.5}
                strokeDasharray="5 3"
              />
              <text
                x={ex}
                y={padT - 5}
                textAnchor="middle"
                fontSize={9.5}
                fontWeight={700}
                fill="#0F7B6C"
              >
                {ev.label}
              </text>
            </g>
          );
        })}

        {/* Active time cursor */}
        {cursorX !== null && (
          <line
            x1={cursorX}
            y1={padT}
            x2={cursorX}
            y2={padT + plotH}
            stroke="#D44C47"
            strokeWidth={1.8}
          />
        )}
      </svg>
    </div>
  );
};

export const WaveformPanel: React.FC<WaveformPanelProps> = ({
  analysis,
  loading,
  error,
  cursorFrame,
  onCursorFrameChange,
  highlightedMetricId,
  onSelectHighlight,
  svgConfig,
  annotations,
}) => {
  const [viewMode, setViewMode] = useState<"stacked" | "tabs">("stacked");
  const [activeTabId, setActiveTabId] = useState<string | null>(null);

  if (error) {
    return (
      <div className="error-box">
        <strong>解析エラー:</strong> {error}
      </div>
    );
  }

  if (!analysis) {
    return (
      <div className="notice-box">
        <div style={{ fontWeight: 700, fontSize: 15, marginBottom: 6 }}>
          物理量ワークベンチ
        </div>
        <div style={{ color: "var(--ink-muted)" }}>
          動画データを読み込んでいます...
        </div>
      </div>
    );
  }

  const totalLen = analysis.time_axis_sec.length;
  let aStart = analysis.trial_meta.active_start;
  let aEnd = analysis.trial_meta.active_end;
  if (annotations?.crop_range) {
    const [cs, ce] = annotations.crop_range;
    const csClamped = Math.max(0, Math.min(totalLen - 1, cs));
    const ceClamped = Math.max(csClamped + 1, Math.min(totalLen, ce + 1));
    aStart = csClamped;
    aEnd = ceClamped;
  }
  const slTimes =
    aEnd > aStart
      ? analysis.time_axis_sec.slice(aStart, aEnd)
      : analysis.time_axis_sec;
  const slFrames =
    aEnd > aStart ? analysis.frames.slice(aStart, aEnd) : analysis.frames;

  const slicedMetrics = analysis.metrics.map((m) => ({
    ...m,
    series: m.series.map((s) => ({
      ...s,
      values: aEnd > aStart ? s.values.slice(aStart, aEnd) : s.values,
      raw_values: aEnd > aStart ? s.raw_values.slice(aStart, aEnd) : s.raw_values,
      interpolated_mask:
        aEnd > aStart
          ? s.interpolated_mask.slice(aStart, aEnd)
          : s.interpolated_mask,
      comparison_values: Object.fromEntries(
        Object.entries(s.comparison_values).map(([k, arr]) => [
          k,
          aEnd > aStart ? arr.slice(aStart, aEnd) : arr,
        ])
      ),
    })),
  }));

  const currentTime = analysis.time_axis_sec[cursorFrame] ?? 0;
  const effectiveTabId =
    activeTabId && slicedMetrics.some((m) => m.spec_id === activeTabId)
      ? activeTabId
      : slicedMetrics[0]?.spec_id ?? null;

  const visibleMetrics =
    viewMode === "stacked"
      ? slicedMetrics
      : slicedMetrics.filter((m) => m.spec_id === effectiveTabId);

  return (
    <>
      {/* Cursor readout bar */}
      <div className="readout-bar">
        <div className="readout-item">
          <span className="readout-label">時刻</span>
          <span className="readout-val cursor num">{currentTime.toFixed(3)} s</span>
        </div>
        <div className="readout-item">
          <span className="readout-label">フレーム</span>
          <span className="readout-val num">{cursorFrame}</span>
        </div>
        {analysis.metrics.slice(0, 4).map((m) => {
          const s0 = m.series[0];
          const v = s0?.values[cursorFrame];
          return (
            <div key={m.spec_id} className="readout-item">
              <span className="readout-label">{m.label}</span>
              <span className="readout-val num">
                {v !== null && v !== undefined ? v.toFixed(1) : "-"} {s0?.unit}
              </span>
            </div>
          );
        })}
        {loading && (
          <span className="field-label" style={{ marginLeft: "auto" }}>
            再計算中...
          </span>
        )}
      </div>

      {/* View mode toolbar */}
      <div className="sheet-card plot-toolbar">
        <div className="input-with-btn">
          <button
            type="button"
            className={`btn btn-sm ${viewMode === "stacked" ? "btn-primary" : ""}`}
            onClick={() => setViewMode("stacked")}
          >
            縦スタック表示
          </button>
          <button
            type="button"
            className={`btn btn-sm ${viewMode === "tabs" ? "btn-primary" : ""}`}
            onClick={() => setViewMode("tabs")}
          >
            個別タブ表示
          </button>
        </div>
        <span className="field-label">
          グラフをクリック／ドラッグするとスティックフィギュアが連動します
        </span>
      </div>

      {viewMode === "tabs" && slicedMetrics.length > 0 && (
        <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
          {slicedMetrics.map((m) => (
            <button
              key={m.spec_id}
              type="button"
              className={`btn btn-sm ${
                m.spec_id === effectiveTabId ? "btn-primary" : ""
              }`}
              onClick={() => {
                setActiveTabId(m.spec_id);
                onSelectHighlight(m.spec_id);
              }}
            >
              {m.label}
            </button>
          ))}
        </div>
      )}

      {visibleMetrics.length === 0 ? (
        <div className="notice-box">
          有効な物理量がありません。左パネルの「+ 3点角度を追加」または「+ 速度を追加」から指標を登録してください。
        </div>
      ) : (
        visibleMetrics.map((m) => (
          <SinglePlotSvg
            key={m.spec_id}
            metric={m}
            times={slTimes}
            frames={slFrames}
            cursorFrame={cursorFrame}
            onCursorFrameChange={onCursorFrameChange}
            showRaw={svgConfig.show_raw}
            showInterpStyle={svgConfig.show_interpolated_style}
            highlighted={highlightedMetricId === m.spec_id}
            onClickPanel={() => onSelectHighlight(m.spec_id)}
            annotations={annotations}
          />
        ))
      )}
    </>
  );
};
