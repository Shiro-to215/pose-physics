import React, { useEffect, useState } from "react";
import type {
  AnalysisResponse,
  MetricResultPayload,
  SkeletonMeta,
} from "../types/api";

interface StickFigureStageProps {
  analysis: AnalysisResponse | null;
  skeletonMeta: SkeletonMeta | null;
  cursorFrame: number;
  onCursorFrameChange: (frame: number) => void;
  highlightedMetric: MetricResultPayload | null;
}

function resolvePointAtFrame(
  name: string,
  frameXy: ([number | null, number | null] | null)[] | undefined,
  kpNames: string[]
): [number, number] | null {
  if (!frameXy) return null;
  const idx = kpNames.indexOf(name);
  if (idx >= 0) {
    const p = frameXy[idx];
    if (p && p[0] !== null && p[1] !== null) return [p[0], p[1]];
    return null;
  }
  const avg = (a: string, b: string): [number, number] | null => {
    const pa = resolvePointAtFrame(a, frameXy, kpNames);
    const pb = resolvePointAtFrame(b, frameXy, kpNames);
    if (!pa || !pb) return null;
    return [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])];
  };
  if (name === "mid_hip") return avg("left_hip", "right_hip");
  if (name === "mid_shoulder") return avg("left_shoulder", "right_shoulder");
  if (name === "mid_ankle") return avg("left_ankle", "right_ankle");
  return null;
}

export const StickFigureStage: React.FC<StickFigureStageProps> = ({
  analysis,
  skeletonMeta,
  cursorFrame,
  onCursorFrameChange,
  highlightedMetric,
}) => {
  const [playing, setPlaying] = useState(false);
  const [speedScale, setSpeedScale] = useState<number>(0.25);

  const activeStart = analysis?.trial_meta.active_start ?? 0;
  const activeEnd = Math.max(
    activeStart,
    (analysis?.trial_meta.active_end ?? 1) - 1
  );
  const fps = analysis?.trial_meta.fps ?? 120;

  useEffect(() => {
    if (!playing || !analysis) return;
    const intervalMs = Math.max(16, Math.round(1000 / Math.max(1, fps * speedScale)));
    const stepFrames = Math.max(1, Math.round((fps * speedScale * intervalMs) / 1000));
    const timer = window.setInterval(() => {
      onCursorFrameChange(
        cursorFrame + stepFrames > activeEnd ? activeStart : cursorFrame + stepFrames
      );
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [playing, analysis, cursorFrame, activeStart, activeEnd, fps, speedScale, onCursorFrameChange]);

  if (!analysis || !skeletonMeta) {
    return (
      <div className="section-block">
        <h3 className="section-title">2D スティックピクチャ</h3>
        <div
          className="stick-svg-wrap"
          style={{
            height: 220,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            color: "var(--ink-muted)",
            fontSize: 12,
          }}
        >
          解析データ未読込
        </div>
      </div>
    );
  }

  const { xy_m, valid_mask, interpolated_mask, skeleton_edges, bounds_m } =
    analysis.stick_figure;
  const frameXy = xy_m[cursorFrame];
  const frameValid = valid_mask[cursorFrame] ?? [];
  const frameInterp = interpolated_mask[cursorFrame] ?? [];

  const W = 304;
  const H = 228;
  const pad = 18;
  const dx = Math.max(0.5, bounds_m.xmax - bounds_m.xmin);
  const dy = Math.max(0.5, bounds_m.ymax - bounds_m.ymin);
  const scale = Math.min((W - 2 * pad) / dx, (H - 2 * pad) / dy);
  const ox = pad + (W - 2 * pad - dx * scale) / 2;
  const oy = H - pad - (H - 2 * pad - dy * scale) / 2;

  const toX = (mx: number) => ox + (mx - bounds_m.xmin) * scale;
  const toY = (my: number) => oy - (my - bounds_m.ymin) * scale;

  // Compute grid ticks at 0.5m or 1.0m
  const stepM = dx > 4.0 ? 1.0 : 0.5;
  const xTicks: number[] = [];
  for (
    let gx = Math.ceil(bounds_m.xmin / stepM) * stepM;
    gx <= bounds_m.xmax;
    gx += stepM
  ) {
    xTicks.push(Number(gx.toFixed(2)));
  }
  const yTicks: number[] = [];
  for (
    let gy = Math.ceil(bounds_m.ymin / 0.5) * 0.5;
    gy <= bounds_m.ymax;
    gy += 0.5
  ) {
    yTicks.push(Number(gy.toFixed(2)));
  }

  // Highlight overlay (angle arc or velocity arrow)
  let angleOverlay: React.ReactNode = null;
  let velOverlay: React.ReactNode = null;

  if (highlightedMetric && frameXy) {
    const meta = highlightedMetric.overlay_meta;
    if (meta.kind === "angle") {
      const pa = resolvePointAtFrame(String(meta.a), frameXy, skeletonMeta.keypoint_names);
      const pb = resolvePointAtFrame(String(meta.b), frameXy, skeletonMeta.keypoint_names);
      const cName = String(meta.c);
      const pc =
        cName === "horizontal"
          ? pb
            ? ([pb[0] + 0.45, pb[1]] as [number, number])
            : null
          : cName === "vertical"
          ? pb
            ? ([pb[0], pb[1] + 0.45] as [number, number])
            : null
          : resolvePointAtFrame(cName, frameXy, skeletonMeta.keypoint_names);

      if (pa && pb && pc) {
        const ax = toX(pa[0]);
        const ay = toY(pa[1]);
        const bx = toX(pb[0]);
        const by = toY(pb[1]);
        const cx = toX(pc[0]);
        const cy = toY(pc[1]);

        const ang1 = Math.atan2(ay - by, ax - bx);
        const ang2 = Math.atan2(cy - by, cx - bx);
        let diff = ang2 - ang1;
        while (diff > Math.PI) diff -= 2 * Math.PI;
        while (diff < -Math.PI) diff += 2 * Math.PI;
        const r = 18;
        const sx = bx + r * Math.cos(ang1);
        const sy = by + r * Math.sin(ang1);
        const ex = bx + r * Math.cos(ang1 + diff);
        const ey = by + r * Math.sin(ang1 + diff);
        const sweep = diff >= 0 ? 1 : 0;
        const val = highlightedMetric.series[0]?.values[cursorFrame];

        angleOverlay = (
          <g>
            <line x1={bx} y1={by} x2={ax} y2={ay} stroke="#D44C47" strokeWidth={2.5} />
            <line
              x1={bx}
              y1={by}
              x2={cx}
              y2={cy}
              stroke="#D44C47"
              strokeWidth={2.5}
              strokeDasharray={cName === "horizontal" || cName === "vertical" ? "4 3" : undefined}
            />
            <path
              d={`M ${sx} ${sy} A ${r} ${r} 0 0 ${sweep} ${ex} ${ey}`}
              fill="none"
              stroke="#D44C47"
              strokeWidth={2}
            />
            {val !== null && val !== undefined && (
              <text
                x={bx + 8}
                y={by - 10}
                fill="#D44C47"
                fontSize={11}
                fontWeight={700}
              >
                {val.toFixed(1)}°
              </text>
            )}
          </g>
        );
      }
    } else if (meta.kind === "velocity") {
      const p = resolvePointAtFrame(String(meta.point), frameXy, skeletonMeta.keypoint_names);
      const vxSeries = highlightedMetric.series.find((s) => s.key === "vx");
      const vySeries = highlightedMetric.series.find((s) => s.key === "vy");
      const spdSeries = highlightedMetric.series.find((s) => s.key === "speed");
      const vx = vxSeries?.values[cursorFrame] ?? null;
      const vy = vySeries?.values[cursorFrame] ?? null;
      const spd = spdSeries?.values[cursorFrame] ?? null;
      if (p && vx !== null && vy !== null) {
        const x1 = toX(p[0]);
        const y1 = toY(p[1]);
        const dtScale = 0.08;
        const x2 = toX(p[0] + vx * dtScale);
        const y2 = toY(p[1] + vy * dtScale);
        velOverlay = (
          <g>
            <defs>
              <marker
                id="vel-arrow"
                markerWidth="7"
                markerHeight="7"
                refX="5"
                refY="3.5"
                orient="auto"
              >
                <polygon points="0 0, 7 3.5, 0 7" fill="#D44C47" />
              </marker>
            </defs>
            <circle cx={x1} cy={y1} r={4.5} fill="#D44C47" />
            <line
              x1={x1}
              y1={y1}
              x2={x2}
              y2={y2}
              stroke="#D44C47"
              strokeWidth={2.4}
              markerEnd="url(#vel-arrow)"
            />
            {spd !== null && (
              <text x={x2 + 4} y={y2 - 4} fill="#D44C47" fontSize={11} fontWeight={700}>
                {spd.toFixed(2)} m/s
              </text>
            )}
          </g>
        );
      }
    }
  }

  const timeSec = analysis.time_axis_sec[cursorFrame] ?? 0;

  return (
    <div className="section-block">
      <div className="section-title">
        <span>2D スティックピクチャ</span>
        <span className="num" style={{ fontSize: 12, color: "var(--ink-muted)" }}>
          t={timeSec.toFixed(3)}s (F{cursorFrame})
        </span>
      </div>

      <div className="stick-svg-wrap">
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block" }}>
          {/* Grid lines */}
          {xTicks.map((gx) => (
            <line
              key={`gx-${gx}`}
              x1={toX(gx)}
              y1={0}
              x2={toX(gx)}
              y2={H}
              stroke="#EFEFED"
              strokeWidth={1}
            />
          ))}
          {yTicks.map((gy) => (
            <line
              key={`gy-${gy}`}
              x1={0}
              y1={toY(gy)}
              x2={W}
              y2={toY(gy)}
              stroke={gy === 0 ? "#D3D3CE" : "#EFEFED"}
              strokeWidth={gy === 0 ? 1.4 : 1}
            />
          ))}

          {/* Skeleton bones */}
          {frameXy &&
            skeleton_edges.map(([i, j], idx) => {
              const pi = frameXy[i];
              const pj = frameXy[j];
              if (!pi || !pj || pi[0] === null || pi[1] === null || pj[0] === null || pj[1] === null) {
                return null;
              }
              const isInterp = frameInterp[i] || frameInterp[j];
              return (
                <line
                  key={idx}
                  x1={toX(pi[0])}
                  y1={toY(pi[1])}
                  x2={toX(pj[0])}
                  y2={toY(pj[1])}
                  stroke={isInterp ? "#9B9A97" : "#2383E2"}
                  strokeWidth={2}
                  strokeDasharray={isInterp ? "3 2" : undefined}
                />
              );
            })}

          {/* Highlight overlay */}
          {angleOverlay}
          {velOverlay}

          {/* Keypoint nodes */}
          {frameXy &&
            frameXy.map((p, idx) => {
              if (!p || p[0] === null || p[1] === null) return null;
              const isValid = frameValid[idx];
              const isInterp = frameInterp[idx];
              return (
                <circle
                  key={idx}
                  cx={toX(p[0])}
                  cy={toY(p[1])}
                  r={isInterp ? 3.2 : 2.8}
                  fill={isInterp ? "#FFFFFF" : isValid ? "#37352F" : "#D3D3CE"}
                  stroke={isInterp ? "#D44C47" : "#FFFFFF"}
                  strokeWidth={isInterp ? 1.4 : 0.8}
                />
              );
            })}

          <text x={8} y={14} fontSize={10} fill="#787774">
            実空間平面 (m) / 破線=補間
          </text>
        </svg>
      </div>

      <input
        type="range"
        className="scrubber"
        min={activeStart}
        max={activeEnd}
        value={Math.min(Math.max(cursorFrame, activeStart), activeEnd)}
        onChange={(e) => {
          setPlaying(false);
          onCursorFrameChange(Number(e.target.value));
        }}
      />

      <div className="playback-controls">
        <button
          type="button"
          className="btn btn-sm"
          onClick={() => {
            setPlaying(false);
            onCursorFrameChange(activeStart);
          }}
        >
          |&lt;
        </button>
        <button
          type="button"
          className="btn btn-sm"
          onClick={() => {
            setPlaying(false);
            onCursorFrameChange(Math.max(activeStart, cursorFrame - 1));
          }}
        >
          &lt;
        </button>
        <button
          type="button"
          className="btn btn-primary btn-sm"
          style={{ minWidth: 62 }}
          onClick={() => setPlaying((p) => !p)}
        >
          {playing ? "停止" : "再生"}
        </button>
        <button
          type="button"
          className="btn btn-sm"
          onClick={() => {
            setPlaying(false);
            onCursorFrameChange(Math.min(activeEnd, cursorFrame + 1));
          }}
        >
          &gt;
        </button>
        <button
          type="button"
          className="btn btn-sm"
          onClick={() => {
            setPlaying(false);
            onCursorFrameChange(activeEnd);
          }}
        >
          &gt;|
        </button>
        <select
          className="select-box-inline"
          style={{ marginLeft: "auto" }}
          value={speedScale}
          onChange={(e) => setSpeedScale(Number(e.target.value))}
        >
          <option value={1}>1.0x</option>
          <option value={0.5}>0.5x</option>
          <option value={0.25}>0.25x</option>
        </select>
      </div>
    </div>
  );
};
