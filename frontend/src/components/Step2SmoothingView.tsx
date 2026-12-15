import React, { useEffect, useMemo, useState } from "react";
import { computeNiceAxis, formatNiceTick } from "../utils/niceTicks";
import type {
  MidHipCurve,
  PipelineConfig,
  PresetItem,
  ResidualAnalysisPayload,
  SkeletonMeta,
  SmoothingConfig,
  SmoothingPreviewResponse,
  VideoDescriptor,
} from "../types/api";
import { PresetSelector } from "./PresetSelector";

interface Step2SmoothingViewProps {
  videos: VideoDescriptor[];
  activeVideoDir: string;
  onSelectActiveVideo: (poseDir: string) => void;
  normPath: string;
  config: PipelineConfig;
  onConfigChange: (next: PipelineConfig) => void;
  skeletonMeta: SkeletonMeta | null;
  onBackStep: () => void;
  onNextStep: () => void;
}

const QUICK_HZ_LIST = [6, 8, 10, 12, 15];

const COMP_OTHER_CANDIDATES: {
  id: string;
  label: string;
  cfg: Partial<SmoothingConfig> & { method: SmoothingConfig["method"] };
}[] = [
  {
    id: "cd_12",
    label: "臨界減衰 (12 Hz)",
    cfg: { method: "critically_damped", cutoff_hz: 12, order: 4, winter_correction: true },
  },
  {
    id: "whit_q12",
    label: "Whittaker 5次 (12 Hz)",
    cfg: {
      method: "weighted_whittaker",
      cutoff_hz: 12,
      whittaker_order: 3,
      whittaker_robust: false,
      whittaker_auto_gcv: false,
    },
  },
  {
    id: "kalman_12",
    label: "RTSカルマン (12 Hz)",
    cfg: { method: "rts_kalman", cutoff_hz: 12, kalman_adaptive: true },
  },
  {
    id: "sg_45",
    label: "Savitzky-Golay (45 ms)",
    cfg: { method: "savgol", window_ms: 45, polyorder: 3 },
  },
  {
    id: "ma_45",
    label: "移動平均 (45 ms)",
    cfg: { method: "moving_average", window_ms: 45 },
  },
];

const COMP_COLORS = ["#0F7B6C", "#D97706", "#7C3AED", "#DB2777", "#0284C7"];

function makeBaseSmoothing(base: SmoothingConfig): SmoothingConfig {
  return {
    ...base,
    hampel_enabled: base.hampel_enabled,
    use_body_group_cutoffs: false,
  };
}

function buildPointsList(
  xs: (number | null)[],
  ys: (number | null)[],
  toX: (x: number) => number,
  toY: (y: number) => number
): string[] {
  const paths: string[] = [];
  let current: string[] = [];
  const n = Math.min(xs.length, ys.length);
  for (let i = 0; i < n; i++) {
    const xv = xs[i];
    const yv = ys[i];
    if (
      xv !== null &&
      yv !== null &&
      Number.isFinite(xv) &&
      Number.isFinite(yv)
    ) {
      current.push(`${toX(xv).toFixed(1)},${toY(yv).toFixed(1)}`);
    } else {
      if (current.length >= 2) paths.push(current.join(" "));
      current = [];
    }
  }
  if (current.length >= 2) paths.push(current.join(" "));
  return paths;
}

interface MidHipChartProps {
  title: string;
  xUnit: string;
  yUnit: string;
  rawX: (number | null)[];
  rawY: (number | null)[];
  primaryX: (number | null)[];
  primaryY: (number | null)[];
  comparisons: { label: string; xs: (number | null)[]; ys: (number | null)[] }[];
  showRaw: boolean;
  isTimeChart: boolean;
  cursorLocalIdx: number;
  framesSlice: number[];
  timesSlice: number[];
  onCursorFrameChange?: (frame: number) => void;
  showGroundGuide?: boolean;
}

const MidHipChart: React.FC<MidHipChartProps> = ({
  title,
  xUnit,
  yUnit,
  rawX,
  rawY,
  primaryX,
  primaryY,
  comparisons,
  showRaw,
  isTimeChart,
  cursorLocalIdx,
  framesSlice,
  timesSlice,
  onCursorFrameChange,
  showGroundGuide = false,
}) => {
  const W = 820;
  const H = 200;
  const padL = 56;
  const padR = 18;
  const padT = 14;
  const padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const { xMin, xMax, yMin, yMax, xAxis, yAxis } = useMemo(() => {
    let mnX = Infinity;
    let mxX = -Infinity;
    let mnY = Infinity;
    let mxY = -Infinity;

    const scan = (xs: (number | null)[], ys: (number | null)[]) => {
      const n = Math.min(xs.length, ys.length);
      for (let i = 0; i < n; i++) {
        const xv = xs[i];
        const yv = ys[i];
        if (xv !== null && Number.isFinite(xv)) {
          if (xv < mnX) mnX = xv;
          if (xv > mxX) mxX = xv;
        }
        if (yv !== null && Number.isFinite(yv)) {
          if (yv < mnY) mnY = yv;
          if (yv > mxY) mxY = yv;
        }
      }
    };

    scan(primaryX, primaryY);
    if (showRaw) scan(rawX, rawY);
    for (const c of comparisons) scan(c.xs, c.ys);

    if (!Number.isFinite(mnX) || !Number.isFinite(mxX)) {
      mnX = 0;
      mxX = 1;
    }
    if (!Number.isFinite(mnY) || !Number.isFinite(mxY)) {
      mnY = 0;
      mxY = 1;
    }
    const yAx = computeNiceAxis(mnY, mxY, {
      targetTicks: 5,
      includeZeroIfNear: true,
      isTime: false,
    });
    const xAx = computeNiceAxis(mnX, mxX, {
      targetTicks: 6,
      includeZeroIfNear: !isTimeChart,
      isTime: isTimeChart,
    });
    return {
      xMin: isTimeChart ? mnX : xAx.min,
      xMax: isTimeChart ? (mxX > mnX ? mxX : mnX + 1) : xAx.max,
      yMin: yAx.min,
      yMax: yAx.max,
      xAxis: xAx,
      yAxis: yAx,
    };
  }, [rawX, rawY, primaryX, primaryY, comparisons, showRaw, isTimeChart]);

  const toX = (v: number) => padL + ((v - xMin) / (xMax - xMin)) * plotW;
  const toY = (v: number) => padT + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

  const yTicks = yAxis.ticks;
  const xTicks = isTimeChart
    ? xAxis.ticks.filter((xv) => xv >= xMin - 1e-9 && xv <= xMax + 1e-9)
    : xAxis.ticks;

  const handlePointer = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!isTimeChart || !onCursorFrameChange || timesSlice.length === 0) return;
    if (e.type === "pointermove" && e.buttons !== 1) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * W;
    const clamped = Math.min(Math.max(relX, padL), W - padR);
    const targetTime = xMin + ((clamped - padL) / plotW) * (xMax - xMin);
    let bestIdx = 0;
    let bestDist = Infinity;
    for (let i = 0; i < timesSlice.length; i++) {
      const d = Math.abs(timesSlice[i] - targetTime);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }
    onCursorFrameChange(framesSlice[bestIdx]);
  };

  const curPx =
    cursorLocalIdx >= 0 && cursorLocalIdx < primaryX.length
      ? primaryX[cursorLocalIdx]
      : null;
  const curPy =
    cursorLocalIdx >= 0 && cursorLocalIdx < primaryY.length
      ? primaryY[cursorLocalIdx]
      : null;

  return (
    <div className="plot-panel" style={{ cursor: isTimeChart ? "crosshair" : "default" }}>
      <div className="plot-panel-header">
        <div className="plot-panel-title">
          {title}{" "}
          <span className="field-label">
            ({xUnit} / {yUnit})
          </span>
        </div>
        <div className="plot-panel-stats num">
          {curPx !== null && curPy !== null
            ? `${xUnit === "s" ? "t" : "X"}=${curPx.toFixed(2)}${xUnit} ・ ${
                yUnit.startsWith("m/s") ? "V" : "Y"
              }=${curPy.toFixed(3)} ${yUnit}`
            : "-"}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        width="100%"
        style={{ display: "block", userSelect: "none", touchAction: "none" }}
        onPointerDown={handlePointer}
        onPointerMove={handlePointer}
      >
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
                x={padL - 7}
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

        {xTicks.map((xv, i) => {
          const isZeroX = !isTimeChart && Math.abs(xv) < 1e-9;
          return (
            <g key={`xt-${i}`}>
              <line
                x1={toX(xv)}
                y1={padT}
                x2={toX(xv)}
                y2={padT + plotH}
                stroke={isZeroX ? "#94A3B8" : "#F4F4F2"}
                strokeWidth={isZeroX ? 1.2 : 1}
              />
              <text
                x={toX(xv)}
                y={H - 8}
                textAnchor="middle"
                fontSize={10.5}
                fontWeight={isZeroX ? 700 : 400}
                fill={isZeroX ? "#374151" : "#787774"}
                className="num"
              >
                {formatNiceTick(xv, xAxis.step)}
                {xUnit}
              </text>
            </g>
          );
        })}

        {showGroundGuide && yMin <= 0 && yMax >= 0 && !yTicks.some((yv) => Math.abs(yv) < 1e-9) && (
          <line
            x1={padL}
            y1={toY(0)}
            x2={W - padR}
            y2={toY(0)}
            stroke="#64748B"
            strokeWidth={1.4}
          />
        )}

        <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#C7C6C0" strokeWidth={1} />
        <line
          x1={padL}
          y1={padT + plotH}
          x2={W - padR}
          y2={padT + plotH}
          stroke="#C7C6C0"
          strokeWidth={1}
        />

        {showRaw &&
          buildPointsList(rawX, rawY, toX, toY).map((pts, k) => (
            <polyline
              key={`raw-${k}`}
              fill="none"
              stroke="#9B9A97"
              strokeOpacity={0.55}
              strokeWidth={1.2}
              points={pts}
            />
          ))}

        {comparisons.map((cmp, cIdx) =>
          buildPointsList(cmp.xs, cmp.ys, toX, toY).map((pts, k) => (
            <polyline
              key={`cmp-${cmp.label}-${k}`}
              fill="none"
              stroke={COMP_COLORS[cIdx % COMP_COLORS.length]}
              strokeWidth={1.6}
              strokeDasharray="5 3 1.5 3"
              points={pts}
            />
          ))
        )}

        {buildPointsList(primaryX, primaryY, toX, toY).map((pts, k) => (
          <polyline
            key={`pri-${k}`}
            fill="none"
            stroke="#2383E2"
            strokeWidth={2.2}
            points={pts}
          />
        ))}

        {curPx !== null && Number.isFinite(curPx) && (
          <>
            {isTimeChart && (
              <line
                x1={toX(curPx)}
                y1={padT}
                x2={toX(curPx)}
                y2={padT + plotH}
                stroke="#D44C47"
                strokeWidth={1.6}
              />
            )}
            {curPy !== null && Number.isFinite(curPy) && (
              <circle
                cx={toX(curPx)}
                cy={toY(curPy)}
                r={4.2}
                fill="#D44C47"
                stroke="#FFFFFF"
                strokeWidth={1.3}
              />
            )}
          </>
        )}
      </svg>
    </div>
  );
};

interface ResidualChartProps {
  residual: ResidualAnalysisPayload;
  activeCutoffHz: number;
  onApplyCutoff: (hz: number) => void;
  onApplyGroupCutoffs: (groups: { trunk: number; mid: number; distal: number }) => void;
}

const WinterResidualChart: React.FC<ResidualChartProps> = ({
  residual,
  activeCutoffHz,
  onApplyCutoff,
  onApplyGroupCutoffs,
}) => {
  const {
    cutoffs_hz,
    rms_total_mm,
    rms_x_mm,
    rms_y_mm,
    recommended_hz,
    recommended_hz_x,
    recommended_hz_y,
    noise_line_slope,
    noise_line_intercept_mm,
    noise_line_r2,
    challis_recommended_hz,
    group_recommendations,
  } = residual;
  if (!cutoffs_hz || cutoffs_hz.length < 2) return null;

  const W = 820;
  const H = 190;
  const padL = 56;
  const padR = 18;
  const padT = 16;
  const padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const xMin = cutoffs_hz[0];
  const xMax = cutoffs_hz[cutoffs_hz.length - 1];
  const yMaxRaw = Math.max(...rms_total_mm, ...rms_x_mm, ...rms_y_mm, 1);
  const yMax = yMaxRaw * 1.1;
  const toX = (f: number) => padL + ((f - xMin) / Math.max(1e-6, xMax - xMin)) * plotW;
  const toY = (r: number) => padT + plotH - (r / Math.max(1e-6, yMax)) * plotH;

  const makePts = (ys: number[]) =>
    cutoffs_hz.map((f, i) => `${toX(f).toFixed(1)},${toY(ys[i]).toFixed(1)}`).join(" ");

  const hasNoiseLine =
    noise_line_slope !== null && noise_line_intercept_mm !== null;

  const canApplyWinterGroups =
    group_recommendations?.trunk?.winter_hz != null &&
    group_recommendations?.mid?.winter_hz != null &&
    group_recommendations?.distal?.winter_hz != null;

  const canApplyChallisGroups =
    group_recommendations?.trunk?.challis_hz != null &&
    group_recommendations?.mid?.challis_hz != null &&
    group_recommendations?.distal?.challis_hz != null;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      <div className="notion-card" style={{ padding: "14px 16px" }}>
        <div className="notion-card-header" style={{ flexWrap: "wrap", gap: 8 }}>
          <div>
            <h3 className="notion-card-title">
              Winter (2009) 残差解析 &amp; Challis (1999) 自己相関解析
            </h3>
            <div className="field-label">
              フル帯域（〜0.44 fs）で高周波ノイズ回帰直線（R²=
              {noise_line_r2 != null ? noise_line_r2.toFixed(3) : "-"}）と残差自己相関を評価。
              {recommended_hz_x != null && recommended_hz_y != null && (
                <>
                  {" "}
                  Winter X={recommended_hz_x.toFixed(1)} Hz / Y={recommended_hz_y.toFixed(1)} Hz
                </>
              )}
            </div>
          </div>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            {recommended_hz !== null && (
              <button
                type="button"
                className="btn btn-sm btn-primary"
                onClick={() => onApplyCutoff(Math.round(recommended_hz * 2) / 2)}
                title="Winter (2009) 推奨カットオフを適用"
              >
                Winter 推奨: {recommended_hz.toFixed(1)} Hz を適用
              </button>
            )}
            {challis_recommended_hz != null && (
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => onApplyCutoff(challis_recommended_hz)}
                title="Challis (1999) 残差自己相関法による推奨カットオフを適用"
              >
                Challis 推奨: {challis_recommended_hz.toFixed(1)} Hz を適用
              </button>
            )}
          </div>
        </div>

        <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block" }}>
          {[0, 0.25, 0.5, 0.75, 1].map((r, i) => {
            const yv = r * yMax;
            return (
              <g key={i}>
                <line x1={padL} y1={toY(yv)} x2={W - padR} y2={toY(yv)} stroke="#EFEFED" />
                <text x={padL - 7} y={toY(yv) + 3.5} textAnchor="end" fontSize={10.5} fill="#787774" className="num">
                  {yv.toFixed(1)}
                </text>
              </g>
            );
          })}
          {cutoffs_hz
            .filter((_, idx) => idx % 3 === 0 || idx === cutoffs_hz.length - 1)
            .map((f) => (
              <text key={f} x={toX(f)} y={H - 8} textAnchor="middle" fontSize={10.5} fill="#787774" className="num">
                {f}Hz
              </text>
            ))}

          <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#C7C6C0" />
          <line x1={padL} y1={padT + plotH} x2={W - padR} y2={padT + plotH} stroke="#C7C6C0" />

          {hasNoiseLine && (
            <line
              x1={toX(xMin)}
              y1={toY(Math.max(0, Math.min(yMax, (noise_line_intercept_mm ?? 0) + (noise_line_slope ?? 0) * xMin)))}
              x2={toX(xMax)}
              y2={toY(Math.max(0, Math.min(yMax, (noise_line_intercept_mm ?? 0) + (noise_line_slope ?? 0) * xMax)))}
              stroke="#9B9A97"
              strokeDasharray="4 3"
              strokeWidth={1.3}
            />
          )}

          <polyline fill="none" stroke="#9B9A97" strokeWidth={1.1} strokeDasharray="2 2" points={makePts(rms_x_mm)} />
          <polyline fill="none" stroke="#0F7B6C" strokeWidth={1.1} strokeDasharray="2 2" points={makePts(rms_y_mm)} />
          <polyline fill="none" stroke="#2383E2" strokeWidth={2.2} points={makePts(rms_total_mm)} />

          {recommended_hz !== null && (
            <line
              x1={toX(recommended_hz)}
              y1={padT}
              x2={toX(recommended_hz)}
              y2={padT + plotH}
              stroke="#0F7B6C"
              strokeWidth={1.6}
              strokeDasharray="4 2"
            />
          )}

          {challis_recommended_hz != null && (
            <line
              x1={toX(challis_recommended_hz)}
              y1={padT}
              x2={toX(challis_recommended_hz)}
              y2={padT + plotH}
              stroke="#7C3AED"
              strokeWidth={1.5}
              strokeDasharray="2 2"
            />
          )}

          {activeCutoffHz >= xMin && activeCutoffHz <= xMax && (
            <line
              x1={toX(activeCutoffHz)}
              y1={padT}
              x2={toX(activeCutoffHz)}
              y2={padT + plotH}
              stroke="#D44C47"
              strokeWidth={1.5}
            />
          )}

          {cutoffs_hz.map((f, i) => (
            <circle
              key={f}
              cx={toX(f)}
              cy={toY(rms_total_mm[i])}
              r={3.2}
              fill={
                f === challis_recommended_hz
                  ? "#7C3AED"
                  : recommended_hz !== null && Math.abs(f - recommended_hz) < 0.6
                    ? "#0F7B6C"
                    : "#2383E2"
              }
              style={{ cursor: "pointer" }}
              onClick={() => onApplyCutoff(f)}
            >
              <title>{`${f} Hz: ${rms_total_mm[i].toFixed(2)} mm`}</title>
            </circle>
          ))}
        </svg>
      </div>

      {group_recommendations && (
        <div className="notion-card" style={{ padding: "12px 16px" }}>
          <div className="notion-card-header" style={{ flexWrap: "wrap", gap: 8 }}>
            <div>
              <h3 className="notion-card-title">部位別 自動推奨カットオフ（体幹 / 膝・肘 / 足首・手首）</h3>
              <div className="field-label">
                部位差による見かけ骨長伸縮を防ぐため、適用後は Step 1/3 のセグメント長 CV% もご確認ください。
              </div>
            </div>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              {canApplyWinterGroups && (
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  onClick={() =>
                    onApplyGroupCutoffs({
                      trunk: group_recommendations.trunk.winter_hz!,
                      mid: group_recommendations.mid.winter_hz!,
                      distal: group_recommendations.distal.winter_hz!,
                    })
                  }
                >
                  Winter 部位別推奨を適用
                </button>
              )}
              {canApplyChallisGroups && (
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() =>
                    onApplyGroupCutoffs({
                      trunk: group_recommendations.trunk.challis_hz!,
                      mid: group_recommendations.mid.challis_hz!,
                      distal: group_recommendations.distal.challis_hz!,
                    })
                  }
                >
                  Challis 部位別推奨を適用
                </button>
              )}
            </div>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 8 }}>
            {(
              [
                { key: "trunk", title: "体幹・腰 (mid_hip)" },
                { key: "mid", title: "中間 (左右膝平均)" },
                { key: "distal", title: "遠位 (左右足首平均)" },
              ] as const
            ).map(({ key, title }) => {
              const rec = group_recommendations[key];
              return (
                <div
                  key={key}
                  style={{
                    padding: "8px 10px",
                    borderRadius: 6,
                    background: "var(--bg-subtle, #F7F7F5)",
                    border: "1px solid var(--border-subtle, #E9E9E7)",
                  }}
                >
                  <div className="field-label" style={{ fontWeight: 600 }}>
                    {title}
                  </div>
                  <div className="num" style={{ fontSize: 12.5, marginTop: 4 }}>
                    Winter: {rec?.winter_hz != null ? `${rec.winter_hz.toFixed(1)} Hz` : "-"} ・ Challis:{" "}
                    {rec?.challis_hz != null ? `${rec.challis_hz.toFixed(1)} Hz` : "-"}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
};

export const Step2SmoothingView: React.FC<Step2SmoothingViewProps> = ({
  videos,
  activeVideoDir,
  onSelectActiveVideo,
  normPath,
  config,
  onConfigChange,
  skeletonMeta,
  onBackStep,
  onNextStep,
}) => {
  const enabledVideos = videos.filter((v) => v.enabled);
  const [presets, setPresets] = useState<PresetItem[]>([]);
  const [activePreset, setActivePreset] = useState("default");
  const [targetPoint, setTargetPoint] = useState("mid_hip");
  const [preview, setPreview] = useState<SmoothingPreviewResponse | null>(null);
  const [mainTab, setMainTab] = useState<"waveforms" | "diagnostics">("waveforms");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [cursorFrame, setCursorFrame] = useState(0);

  useEffect(() => {
    window.pywebview?.api
      .list_smoothing_presets()
      .then(setPresets)
      .catch(() => undefined);
  }, []);

  useEffect(() => {
    if (!window.pywebview?.api || !activeVideoDir || !normPath.trim()) return;
    let cancelled = false;
    const timer = window.setTimeout(async () => {
      setLoading(true);
      setError(null);
      try {
        const res = await window.pywebview!.api.preview_smoothing(
          activeVideoDir,
          normPath.trim(),
          config,
          targetPoint
        );
        if (!cancelled) {
          setPreview(res);
          setCursorFrame((prev) => {
            const lo = res.trial_meta.active_start;
            const hi = Math.max(lo, res.trial_meta.active_end - 1);
            if (prev < lo || prev > hi) return lo;
            return prev;
          });
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : String(err));
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }, 150);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [activeVideoDir, normPath, config, targetPoint]);

  const updateSmooth = (patch: Partial<SmoothingConfig>) =>
    onConfigChange({
      ...config,
      smoothing: { ...config.smoothing, ...patch },
    });

  const updateGroupCutoff = (grp: "trunk" | "mid" | "distal", hz: number) =>
    updateSmooth({
      group_cutoffs_hz: {
        ...config.smoothing.group_cutoffs_hz,
        [grp]: Math.max(0.5, hz),
      },
    });

  const compKey = (c: SmoothingConfig) =>
    `${c.method}_${c.cutoff_hz}_${c.window_ms}_${c.order}_${Boolean(c.winter_correction)}_${c.whittaker_order}_${Boolean(c.whittaker_robust)}_${Boolean(c.whittaker_auto_gcv)}_${Boolean(c.kalman_adaptive)}`;

  const isHzChecked = (hz: number) =>
    config.svg.comparison_filters.some(
      (c) => c.method === "butterworth" && Math.abs(c.cutoff_hz - hz) < 1e-6
    );

  const toggleHzComparison = (hz: number) => {
    const exists = isHzChecked(hz);
    const next = exists
      ? config.svg.comparison_filters.filter(
          (c) => !(c.method === "butterworth" && Math.abs(c.cutoff_hz - hz) < 1e-6)
        )
      : [
          ...config.svg.comparison_filters,
          {
            ...makeBaseSmoothing(config.smoothing),
            method: "butterworth" as const,
            cutoff_hz: hz,
          },
        ];
    onConfigChange({
      ...config,
      svg: { ...config.svg, comparison_filters: next },
    });
  };

  const isOtherCompChecked = (
    cand: Partial<SmoothingConfig> & { method: SmoothingConfig["method"] }
  ) =>
    config.svg.comparison_filters.some(
      (c) =>
        c.method === cand.method &&
        (cand.window_ms === undefined || c.window_ms === cand.window_ms)
    );

  const toggleOtherComparison = (
    cand: Partial<SmoothingConfig> & { method: SmoothingConfig["method"] },
    checked: boolean
  ) => {
    const full: SmoothingConfig = {
      ...makeBaseSmoothing(config.smoothing),
      ...cand,
    };
    const tk = compKey(full);
    const next = checked
      ? [...config.svg.comparison_filters.filter((c) => compKey(c) !== tk), full]
      : config.svg.comparison_filters.filter(
          (c) =>
            !(
              c.method === cand.method &&
              (cand.window_ms === undefined || c.window_ms === cand.window_ms)
            )
        );
    onConfigChange({
      ...config,
      svg: { ...config.svg, comparison_filters: next },
    });
  };

  const handleSelectPreset = async (name: string) => {
    if (!window.pywebview?.api) return;
    try {
      const loaded = await window.pywebview.api.load_smoothing_preset(name);
      setActivePreset(name);
      onConfigChange({
        ...config,
        smoothing: loaded.smoothing,
        svg: {
          ...config.svg,
          show_raw: loaded.show_raw,
          comparison_filters: loaded.comparison_filters,
        },
      });
    } catch (err) {
      setError(String(err));
    }
  };

  const handleSavePreset = async (name: string) => {
    if (!window.pywebview?.api) return;
    const updated = await window.pywebview.api.save_smoothing_preset(name, {
      preset_name: name,
      smoothing: config.smoothing,
      show_raw: config.svg.show_raw,
      comparison_filters: config.svg.comparison_filters,
    });
    setPresets(updated);
    setActivePreset(name);
  };

  const handleDeletePreset = async (name: string) => {
    if (!window.pywebview?.api) return;
    const updated = await window.pywebview.api.delete_smoothing_preset(name);
    setPresets(updated);
    setActivePreset("default");
  };

  const pointOptions = useMemo(() => {
    const base = [
      { value: "mid_hip", label: "腰中点 (既定・体幹)" },
      { value: "mid_shoulder", label: "肩中点 (体幹)" },
      { value: "mid_ankle", label: "足首中点 (末端)" },
    ];
    if (!skeletonMeta) return base;
    const kps = skeletonMeta.keypoint_names.map((name, i) => ({
      value: name,
      label: `${skeletonMeta.keypoint_names_ja[i]} (${name})`,
    }));
    return [...base, ...kps];
  }, [skeletonMeta]);

  const sliceData = useMemo(() => {
    if (!preview) return null;
    const s = preview.trial_meta.active_start;
    const e = preview.trial_meta.active_end;
    const sliceArr = <T,>(arr: T[]) => (e > s ? arr.slice(s, e) : arr);
    const sliceCurve = (c: MidHipCurve) => ({
      label: c.label,
      x_m: sliceArr(c.x_m),
      y_m: sliceArr(c.y_m),
      vx_mps: sliceArr(c.vx_mps),
      vy_mps: sliceArr(c.vy_mps),
      metrics: c.metrics,
    });
    const times = sliceArr(preview.time_axis_sec);
    const frames = sliceArr(preview.frames);
    return {
      times,
      frames,
      raw: sliceCurve(preview.raw),
      primary: sliceCurve(preview.primary),
      comparisons: preview.comparisons.map(sliceCurve),
    };
  }, [preview]);

  const cursorLocalIdx = sliceData ? sliceData.frames.indexOf(cursorFrame) : -1;
  const currentTime = preview?.time_axis_sec[cursorFrame] ?? 0;
  const usesCutoffHz =
    config.smoothing.method === "butterworth" ||
    config.smoothing.method === "critically_damped" ||
    config.smoothing.method === "weighted_whittaker" ||
    config.smoothing.method === "rts_kalman";

  return (
    <div className="step2-grid">
      {/* Left Sidebar */}
      <aside className="sidebar-pane">
        {enabledVideos.length >= 2 && (
          <div className="section-block">
            <h3 className="section-title">プレビュー代表動画</h3>
            <select
              className="select-box"
              value={activeVideoDir}
              onChange={(e) => onSelectActiveVideo(e.target.value)}
            >
              {enabledVideos.map((v) => (
                <option key={v.pose_dir} value={v.pose_dir}>
                  {v.id}
                  {v.camera_id ? ` (${v.camera_id})` : ""} — {v.fps.toFixed(0)}fps
                </option>
              ))}
            </select>
          </div>
        )}

        <div className="section-block">
          <h3 className="section-title">プレビュー対象部位</h3>
          <select
            className="select-box"
            value={targetPoint}
            onChange={(e) => setTargetPoint(e.target.value)}
          >
            {pointOptions.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
        </div>

        <PresetSelector
          title="平滑化プリセット"
          presets={presets}
          activePreset={activePreset}
          placeholder="例: 空中-8Hz"
          onSelect={(n) => void handleSelectPreset(n)}
          onSave={handleSavePreset}
          onDelete={handleDeletePreset}
        />

        {/* Pre-filter: Hampel spike removal */}
        <div className="section-block">
          <h3 className="section-title">前段スパイク除去 (Hampel)</h3>
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={config.smoothing.hampel_enabled}
              onChange={(e) =>
                updateSmooth({ hampel_enabled: e.target.checked })
              }
            />
            突発スパイクを中央値で除去する
          </label>
          {config.smoothing.hampel_enabled && (
            <div className="two-col">
              <div className="field-row">
                <span className="field-label">窓幅 [ms]</span>
                <input
                  type="number"
                  step="5"
                  min={10}
                  max={150}
                  className="input-text num"
                  value={config.smoothing.hampel_window_ms}
                  onChange={(e) =>
                    updateSmooth({
                      hampel_window_ms: Math.max(10, Number(e.target.value) || 35),
                    })
                  }
                />
              </div>
              <div className="field-row">
                <span className="field-label">閾値 (σ倍率)</span>
                <input
                  type="number"
                  step="0.5"
                  min={1.5}
                  max={8}
                  className="input-text num"
                  value={config.smoothing.hampel_n_sigma}
                  onChange={(e) =>
                    updateSmooth({
                      hampel_n_sigma: Math.max(1.5, Number(e.target.value) || 3.0),
                    })
                  }
                />
              </div>
            </div>
          )}
        </div>

        {/* Main Smoothing Filter */}
        <div className="section-block">
          <h3 className="section-title">主フィルタ設定</h3>
          <div className="field-row">
            <span className="field-label">平滑化手法</span>
            <select
              className="select-box"
              value={config.smoothing.method}
              onChange={(e) =>
                updateSmooth({
                  method: e.target.value as SmoothingConfig["method"],
                })
              }
            >
              <option value="butterworth">Butterworth ゼロ位相 (Winter準拠)</option>
              <option value="critically_damped">臨界減衰 ゼロ位相 (Robertson &amp; Dowling)</option>
              <option value="weighted_whittaker">信頼度重み付き平滑化 (Whittaker)</option>
              <option value="rts_kalman">適応RTSカルマンスムーザ</option>
              <option value="savgol">Savitzky-Golay</option>
              <option value="moving_average">単純移動平均</option>
              <option value="none">平滑化なし (生データ)</option>
            </select>
          </div>

          {(config.smoothing.method === "butterworth" ||
            config.smoothing.method === "critically_damped") && (
            <>
              <div className="field-row">
                <span className="field-label">実効次数（往復後）</span>
                <select
                  className="select-box"
                  value={config.smoothing.order}
                  onChange={(e) =>
                    updateSmooth({ order: Number(e.target.value) || 4 })
                  }
                >
                  <option value={2}>2次 (1次×往復)</option>
                  <option value={4}>4次 [標準] (2次×往復)</option>
                  <option value={6}>6次 (3次×往復)</option>
                  <option value={8}>8次 (4次×往復)</option>
                </select>
              </div>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={config.smoothing.winter_correction}
                  onChange={(e) =>
                    updateSmooth({ winter_correction: e.target.checked })
                  }
                />
                往復カットオフ補正を適用（厳密デジタル変換）
              </label>
            </>
          )}

          {config.smoothing.method === "weighted_whittaker" && (
            <>
              <div className="field-row">
                <span className="field-label">差分ペナルティ次数</span>
                <select
                  className="select-box"
                  value={config.smoothing.whittaker_order ?? 3}
                  onChange={(e) =>
                    updateSmooth({ whittaker_order: Number(e.target.value) || 3 })
                  }
                >
                  <option value={3}>3階差分 / 5次スプライン相当 [推奨・放物線無歪み]</option>
                  <option value={2}>2階差分 / 3次スプライン相当</option>
                </select>
              </div>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={Boolean(config.smoothing.whittaker_robust)}
                  onChange={(e) =>
                    updateSmooth({ whittaker_robust: e.target.checked })
                  }
                />
                ロバスト外れ値抑制 (IRLS Tukey重み)
              </label>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={Boolean(config.smoothing.whittaker_auto_gcv)}
                  onChange={(e) =>
                    updateSmooth({ whittaker_auto_gcv: e.target.checked })
                  }
                />
                GCV 自動カットオフ最適化（部位別自動推定）
              </label>
            </>
          )}

          {config.smoothing.method === "rts_kalman" && (
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={config.smoothing.kalman_adaptive ?? true}
                onChange={(e) =>
                  updateSmooth({ kalman_adaptive: e.target.checked })
                }
              />
              衝撃・外れ値適応 (Adaptive Q/R)
            </label>
          )}

          {usesCutoffHz &&
            !(
              config.smoothing.method === "weighted_whittaker" &&
              config.smoothing.whittaker_auto_gcv
            ) && (
            <>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={config.smoothing.use_body_group_cutoffs}
                  onChange={(e) =>
                    updateSmooth({ use_body_group_cutoffs: e.target.checked })
                  }
                />
                部位グループ別に周波数を分ける
              </label>

              {!config.smoothing.use_body_group_cutoffs ? (
                <div className="field-row">
                  <span className="field-label">
                    {config.smoothing.method === "weighted_whittaker" ||
                    config.smoothing.method === "rts_kalman"
                      ? "等価カットオフ [Hz]"
                      : "カットオフ [Hz]"}
                  </span>
                  <input
                    type="number"
                    step="0.5"
                    min={0.5}
                    max={60}
                    className="input-text num"
                    value={config.smoothing.cutoff_hz}
                    onChange={(e) =>
                      updateSmooth({
                        cutoff_hz: Math.max(0.5, Number(e.target.value) || 12),
                      })
                    }
                  />
                </div>
              ) : (
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 6 }}>
                  <div className="field-row">
                    <span className="field-label">体幹・腰</span>
                    <input
                      type="number"
                      step="0.5"
                      min={0.5}
                      max={60}
                      className="input-text num"
                      value={config.smoothing.group_cutoffs_hz.trunk}
                      onChange={(e) =>
                        updateGroupCutoff("trunk", Number(e.target.value) || 8)
                      }
                    />
                  </div>
                  <div className="field-row">
                    <span className="field-label">膝・肘</span>
                    <input
                      type="number"
                      step="0.5"
                      min={0.5}
                      max={60}
                      className="input-text num"
                      value={config.smoothing.group_cutoffs_hz.mid}
                      onChange={(e) =>
                        updateGroupCutoff("mid", Number(e.target.value) || 10)
                      }
                    />
                  </div>
                  <div className="field-row">
                    <span className="field-label">足首・手首</span>
                    <input
                      type="number"
                      step="0.5"
                      min={0.5}
                      max={60}
                      className="input-text num"
                      value={config.smoothing.group_cutoffs_hz.distal}
                      onChange={(e) =>
                        updateGroupCutoff("distal", Number(e.target.value) || 12)
                      }
                    />
                  </div>
                </div>
              )}
            </>
          )}

          {config.smoothing.method === "weighted_whittaker" &&
            config.smoothing.whittaker_auto_gcv && (
              <div className="field-label" style={{ marginTop: 4 }}>
                ※ GCV が各関節・各軸の最適平滑度を自動決定します（手動 Hz 指定不要）。
              </div>
            )}

          {(config.smoothing.method === "savgol" ||
            config.smoothing.method === "moving_average") && (
            <div className="two-col">
              <div className="field-row">
                <span className="field-label">時間窓幅 [ms]</span>
                <input
                  type="number"
                  step="5"
                  min={10}
                  max={300}
                  className="input-text num"
                  value={config.smoothing.window_ms}
                  onChange={(e) =>
                    updateSmooth({
                      window_ms: Math.max(10, Number(e.target.value) || 45),
                    })
                  }
                />
              </div>
              {config.smoothing.method === "savgol" && (
                <div className="field-row">
                  <span className="field-label">多項式次数</span>
                  <input
                    type="number"
                    min={1}
                    max={5}
                    className="input-text num"
                    value={config.smoothing.polyorder}
                    onChange={(e) =>
                      updateSmooth({
                        polyorder: Math.max(1, Number(e.target.value) || 3),
                      })
                    }
                  />
                </div>
              )}
            </div>
          )}

          <div className="field-row">
            <span className="field-label">速度微分方式</span>
            <select
              className="select-box"
              value={config.smoothing.diff_method}
              onChange={(e) =>
                updateSmooth({
                  diff_method: e.target.value as SmoothingConfig["diff_method"],
                })
              }
            >
              <option value="central">中心差分 (標準)</option>
              <option value="savgol">Savitzky-Golay 1階微分</option>
            </select>
          </div>
        </div>

        {/* Bone-length soft regularization */}
        <div className="section-block">
          <h3 className="section-title">骨格構造制約（2D骨長ソフト正則化）</h3>
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={Boolean(config.smoothing.bone_length_reg)}
              onChange={(e) =>
                updateSmooth({ bone_length_reg: e.target.checked })
              }
            />
            骨長変動を抑制する（3%不感帯付き）
          </label>
          {config.smoothing.bone_length_reg && (
            <div className="field-row">
              <span className="field-label">制約強度 (0〜2)</span>
              <input
                type="number"
                step="0.05"
                min={0.05}
                max={2.0}
                className="input-text num"
                value={config.smoothing.bone_length_weight ?? 0.25}
                onChange={(e) =>
                  updateSmooth({
                    bone_length_weight: Math.min(
                      2.0,
                      Math.max(0.0, Number(e.target.value) || 0.25)
                    ),
                  })
                }
              />
            </div>
          )}
        </div>

        {/* Comparison Filters */}
        <div className="section-block">
          <h3 className="section-title">波形比較（ワンクリック重ね表示）</h3>
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={config.svg.show_raw}
              onChange={(e) =>
                onConfigChange({
                  ...config,
                  svg: { ...config.svg, show_raw: e.target.checked },
                })
              }
            />
            生データを重ね表示
          </label>

          <div className="field-row">
            <span className="field-label">Butterworth 周波数比較</span>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
              {QUICK_HZ_LIST.map((hz) => {
                const active = isHzChecked(hz);
                return (
                  <button
                    key={hz}
                    type="button"
                    className={`btn btn-sm num ${active ? "btn-primary" : ""}`}
                    onClick={() => toggleHzComparison(hz)}
                  >
                    {hz} Hz
                  </button>
                );
              })}
            </div>
          </div>

          {COMP_OTHER_CANDIDATES.map((cand) => (
            <label key={cand.id} className="checkbox-row">
              <input
                type="checkbox"
                checked={isOtherCompChecked(cand.cfg)}
                onChange={(e) => toggleOtherComparison(cand.cfg, e.target.checked)}
              />
              {cand.label}
            </label>
          ))}
        </div>

        <div className="sidebar-footer">
          <button type="button" className="btn" onClick={onBackStep}>
            ← 戻る
          </button>
          <button
            type="button"
            className="btn btn-primary"
            onClick={onNextStep}
          >
            物理量算出へ →
          </button>
        </div>
      </aside>

      {/* Main Preview Canvas */}
      <main className="main-canvas">
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 12,
          }}
        >
          <div>
            <h2 className="page-title" style={{ fontSize: 17 }}>
              {preview?.target_label_ja || "腰中点"} 平滑化プレビュー
            </h2>
            <div className="field-label">
              位置軌跡と水平・鉛直速度・残差解析を見比べながら最適な平滑化条件を確認します。
            </div>
          </div>
          <div className="input-with-btn" style={{ gap: 10 }}>
            <div className="mode-tabs" role="tablist">
              <button
                type="button"
                className={`mode-tab ${mainTab === "waveforms" ? "active" : ""}`}
                onClick={() => setMainTab("waveforms")}
              >
                波形プレビュー（軌跡 / Vx / Vy）
              </button>
              <button
                type="button"
                className={`mode-tab ${mainTab === "diagnostics" ? "active" : ""}`}
                onClick={() => setMainTab("diagnostics")}
              >
                残差解析・定量比較
              </button>
            </div>
            {preview && (
              <span className="path-pill num">
                {preview.trial_meta.trial_id} ・{" "}
                {preview.trial_meta.fps.toFixed(1)} fps
              </span>
            )}
          </div>
        </div>

        {error && <div className="error-box">{error}</div>}

        {sliceData && mainTab === "waveforms" && (
          <>
            <div className="legend-bar">
              {config.svg.show_raw && (
                <span className="legend-item">
                  <span
                    className="legend-swatch"
                    style={{ background: "#9B9A97", opacity: 0.7 }}
                  />
                  {sliceData.raw.label}
                </span>
              )}
              <span
                className="legend-item"
                style={{ fontWeight: 600, color: "var(--ink-primary)" }}
              >
                <span
                  className="legend-swatch"
                  style={{ background: "#2383E2", height: 3 }}
                />
                主: {sliceData.primary.label}
              </span>
              {sliceData.comparisons.map((c, idx) => (
                <span key={c.label} className="legend-item">
                  <span
                    className="legend-swatch"
                    style={{
                      background: COMP_COLORS[idx % COMP_COLORS.length],
                    }}
                  />
                  {c.label}
                </span>
              ))}

              <span
                className="num"
                style={{
                  marginLeft: "auto",
                  fontSize: 12,
                  color: "var(--cursor-track)",
                  fontWeight: 600,
                }}
              >
                {loading
                  ? "更新中..."
                  : `t=${currentTime.toFixed(3)}s (F${cursorFrame})`}
              </span>
            </div>

            <div className="midhip-charts-stack">
              <MidHipChart
                title={`1. ${preview?.target_label_ja || "腰中点"} 軌跡（X - Y）`}
                xUnit="m"
                yUnit="m"
                rawX={sliceData.raw.x_m}
                rawY={sliceData.raw.y_m}
                primaryX={sliceData.primary.x_m}
                primaryY={sliceData.primary.y_m}
                comparisons={sliceData.comparisons.map((c) => ({
                  label: c.label,
                  xs: c.x_m,
                  ys: c.y_m,
                }))}
                showRaw={config.svg.show_raw}
                isTimeChart={false}
                cursorLocalIdx={cursorLocalIdx}
                framesSlice={sliceData.frames}
                timesSlice={sliceData.times}
                showGroundGuide={true}
              />

              <MidHipChart
                title={`2. ${preview?.target_label_ja || "腰中点"} 水平速度（Vx）`}
                xUnit="s"
                yUnit="m/s"
                rawX={sliceData.times}
                rawY={sliceData.raw.vx_mps}
                primaryX={sliceData.times}
                primaryY={sliceData.primary.vx_mps}
                comparisons={sliceData.comparisons.map((c) => ({
                  label: c.label,
                  xs: sliceData.times,
                  ys: c.vx_mps,
                }))}
                showRaw={config.svg.show_raw}
                isTimeChart={true}
                cursorLocalIdx={cursorLocalIdx}
                framesSlice={sliceData.frames}
                timesSlice={sliceData.times}
                onCursorFrameChange={setCursorFrame}
              />

              <MidHipChart
                title={`3. ${preview?.target_label_ja || "腰中点"} 鉛直速度（Vy）`}
                xUnit="s"
                yUnit="m/s"
                rawX={sliceData.times}
                rawY={sliceData.raw.vy_mps}
                primaryX={sliceData.times}
                primaryY={sliceData.primary.vy_mps}
                comparisons={sliceData.comparisons.map((c) => ({
                  label: c.label,
                  xs: sliceData.times,
                  ys: c.vy_mps,
                }))}
                showRaw={config.svg.show_raw}
                isTimeChart={true}
                cursorLocalIdx={cursorLocalIdx}
                framesSlice={sliceData.frames}
                timesSlice={sliceData.times}
                onCursorFrameChange={setCursorFrame}
              />
            </div>
          </>
        )}

        {sliceData && mainTab === "diagnostics" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            {preview?.residual_analysis && (
              <WinterResidualChart
                residual={preview.residual_analysis}
                activeCutoffHz={config.smoothing.cutoff_hz}
                onApplyCutoff={(hz) =>
                  updateSmooth({
                    use_body_group_cutoffs: false,
                    cutoff_hz: hz,
                  })
                }
                onApplyGroupCutoffs={(groups) =>
                  updateSmooth({
                    use_body_group_cutoffs: true,
                    group_cutoffs_hz: groups,
                  })
                }
              />
            )}

            <div className="notion-card" style={{ padding: "14px 16px" }}>
              <div className="notion-card-header">
                <h3 className="notion-card-title">定量比較テーブル</h3>
                <span className="field-label">
                  対象: {preview?.target_label_ja || "腰中点"} ・ 加速度ジッターが小さいほど微分波形が滑らかです
                </span>
              </div>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>条件</th>
                    <th className="num">位置残差 RMS [mm]</th>
                    <th className="num">最大 |Vx| [m/s]</th>
                    <th className="num">最大 |Vy| [m/s]</th>
                    <th className="num">加速度ジッター</th>
                  </tr>
                </thead>
                <tbody>
                  {[
                    { tag: "生", curve: sliceData.raw, isPrimary: false },
                    { tag: "主", curve: sliceData.primary, isPrimary: true },
                    ...sliceData.comparisons.map((c) => ({
                      tag: "比較",
                      curve: c,
                      isPrimary: false,
                    })),
                  ].map((row, idx) => {
                    const m = row.curve.metrics;
                    return (
                      <tr
                        key={`${row.tag}-${row.curve.label}-${idx}`}
                        style={
                          row.isPrimary
                            ? { background: "var(--signal-tint)", fontWeight: 600 }
                            : undefined
                        }
                      >
                        <td>
                          [{row.tag}] {row.curve.label}
                        </td>
                        <td className="num">
                          {m?.pos_rms_mm !== null && m?.pos_rms_mm !== undefined
                            ? m.pos_rms_mm.toFixed(2)
                            : "-"}
                        </td>
                        <td className="num">
                          {m?.vx_max_mps !== null && m?.vx_max_mps !== undefined
                            ? m.vx_max_mps.toFixed(2)
                            : "-"}
                        </td>
                        <td className="num">
                          {m?.vy_max_mps !== null && m?.vy_max_mps !== undefined
                            ? m.vy_max_mps.toFixed(2)
                            : "-"}
                        </td>
                        <td className="num">
                          {m?.acc_jitter !== null && m?.acc_jitter !== undefined
                            ? m.acc_jitter.toFixed(1)
                            : "-"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </main>
    </div>
  );
};
