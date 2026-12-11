import React, { useEffect, useMemo, useState } from "react";
import type {
  MidHipCurve,
  PipelineConfig,
  PresetItem,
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
  onBackStep: () => void;
  onNextStep: () => void;
}

const COMP_CANDIDATES: { id: string; label: string; cfg: SmoothingConfig }[] = [
  {
    id: "sg_45",
    label: "Savitzky-Golay (45 ms)",
    cfg: {
      method: "savgol",
      cutoff_hz: 12,
      order: 4,
      window_ms: 45,
      polyorder: 3,
      diff_method: "central",
    },
  },
  {
    id: "bw_6",
    label: "Butterworth (6 Hz)",
    cfg: {
      method: "butterworth",
      cutoff_hz: 6,
      order: 4,
      window_ms: 45,
      polyorder: 3,
      diff_method: "central",
    },
  },
  {
    id: "ma_45",
    label: "移動平均 (45 ms)",
    cfg: {
      method: "moving_average",
      cutoff_hz: 12,
      order: 4,
      window_ms: 45,
      polyorder: 3,
      diff_method: "central",
    },
  },
];

const COMP_COLORS = ["#0F7B6C", "#D97706", "#7C3AED"];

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
  xLabel: string;
  yLabel: string;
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
  const H = 205;
  const padL = 56;
  const padR = 18;
  const padT = 14;
  const padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const { xMin, xMax, yMin, yMax } = useMemo(() => {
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
    if (Math.abs(mxX - mnX) < 1e-6) {
      mnX -= 0.5;
      mxX += 0.5;
    }
    if (Math.abs(mxY - mnY) < 1e-6) {
      mnY -= 0.5;
      mxY += 0.5;
    }
    const mxPad = isTimeChart ? 0 : 0.05 * (mxX - mnX);
    const myPad = 0.09 * (mxY - mnY);
    return {
      xMin: mnX - mxPad,
      xMax: mxX + mxPad,
      yMin: mnY - myPad,
      yMax: mxY + myPad,
    };
  }, [rawX, rawY, primaryX, primaryY, comparisons, showRaw, isTimeChart]);

  const toX = (v: number) => padL + ((v - xMin) / (xMax - xMin)) * plotW;
  const toY = (v: number) => padT + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((r) => yMin + r * (yMax - yMin));
  const xTicks = [0, 0.25, 0.5, 0.75, 1].map((r) => xMin + r * (xMax - xMin));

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
          {title} <span className="field-label">({xUnit} / {yUnit})</span>
        </div>
        <div className="plot-panel-stats num">
          {curPx !== null && curPy !== null
            ? `${xUnit === "s" ? "t" : "X"}=${curPx.toFixed(2)}${xUnit} ・ ${yUnit.startsWith("m/s") ? "V" : "Y"}=${curPy.toFixed(3)} ${yUnit}`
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
        {yTicks.map((yv, i) => (
          <g key={`yt-${i}`}>
            <line
              x1={padL}
              y1={toY(yv)}
              x2={W - padR}
              y2={toY(yv)}
              stroke="#EFEFED"
              strokeWidth={1}
            />
            <text
              x={padL - 7}
              y={toY(yv) + 3.5}
              textAnchor="end"
              fontSize={10.5}
              fill="#787774"
              className="num"
            >
              {yv.toFixed(2)}
            </text>
          </g>
        ))}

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
              {xv.toFixed(2)}
              {xUnit}
            </text>
          </g>
        ))}

        {showGroundGuide && yMin <= 0 && yMax >= 0 && (
          <line
            x1={padL}
            y1={toY(0)}
            x2={W - padR}
            y2={toY(0)}
            stroke="#D3D3CE"
            strokeWidth={1.2}
            strokeDasharray="4 4"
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

        {/* Synced cursor */}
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

export const Step2SmoothingView: React.FC<Step2SmoothingViewProps> = ({
  videos,
  activeVideoDir,
  onSelectActiveVideo,
  normPath,
  config,
  onConfigChange,
  onBackStep,
  onNextStep,
}) => {
  const enabledVideos = videos.filter((v) => v.enabled);
  const [presets, setPresets] = useState<PresetItem[]>([]);
  const [activePreset, setActivePreset] = useState("default");
  const [preview, setPreview] = useState<SmoothingPreviewResponse | null>(null);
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
          config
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
  }, [activeVideoDir, normPath, config]);

  const updateSmooth = (patch: Partial<SmoothingConfig>) =>
    onConfigChange({
      ...config,
      smoothing: { ...config.smoothing, ...patch },
    });

  const compKey = (c: SmoothingConfig) =>
    `${c.method}_${c.cutoff_hz}_${c.window_ms}`;

  const isCompChecked = (cand: SmoothingConfig) => {
    const tk = compKey(cand);
    return config.svg.comparison_filters.some((c) => compKey(c) === tk);
  };

  const toggleComparison = (cand: SmoothingConfig, checked: boolean) => {
    const tk = compKey(cand);
    const next = checked
      ? [...config.svg.comparison_filters.filter((c) => compKey(c) !== tk), cand]
      : config.svg.comparison_filters.filter((c) => compKey(c) !== tk);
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

  return (
    <div className="step2-grid">
      {/* Left Sidebar: Representative Video + Smoothing Preset + Modular Controls */}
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
            <div className="field-label">
              ここで調整した平滑化設定が全 {enabledVideos.length} 動画へ一括適用されます。
            </div>
          </div>
        )}

        <PresetSelector
          title="平滑化プリセット"
          presets={presets}
          activePreset={activePreset}
          placeholder="例: 踏切-12Hz"
          onSelect={(n) => void handleSelectPreset(n)}
          onSave={handleSavePreset}
          onDelete={handleDeletePreset}
        />

        {/* Modular Smoothing Controls (kept cleanly decoupled for Phase 2 extension) */}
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
              <option value="butterworth">Butterworth ゼロ位相</option>
              <option value="savgol">Savitzky-Golay</option>
              <option value="moving_average">単純移動平均</option>
              <option value="none">平滑化なし (生データ)</option>
            </select>
          </div>

          {config.smoothing.method === "butterworth" && (
            <div className="two-col">
              <div className="field-row">
                <span className="field-label">カットオフ [Hz]</span>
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
              <div className="field-row">
                <span className="field-label">次数 (order)</span>
                <input
                  type="number"
                  min={1}
                  max={6}
                  className="input-text num"
                  value={config.smoothing.order}
                  onChange={(e) =>
                    updateSmooth({
                      order: Math.max(1, Number(e.target.value) || 4),
                    })
                  }
                />
              </div>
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

        <div className="section-block">
          <h3 className="section-title">波形比較</h3>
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
          {COMP_CANDIDATES.map((cand) => (
            <label key={cand.id} className="checkbox-row">
              <input
                type="checkbox"
                checked={isCompChecked(cand.cfg)}
                onChange={(e) => toggleComparison(cand.cfg, e.target.checked)}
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

      {/* Main Preview Canvas: Mid-Hip 3-Chart Comparison */}
      <main className="main-canvas">
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 12,
          }}
        >
          <div>
            <h2 className="page-title" style={{ fontSize: 17 }}>
              腰中点（Mid-Hip）平滑化プレビュー
            </h2>
            <div className="field-label">
              腰中点の位置軌跡と水平・鉛直速度を見比べながら、ノイズ除去とピーク保持のバランスを確認します。
            </div>
          </div>
          {preview && (
            <span className="path-pill num">
              {preview.trial_meta.trial_id} ・{" "}
              {preview.trial_meta.fps.toFixed(1)} fps
            </span>
          )}
        </div>

        {error && <div className="error-box">{error}</div>}

        {/* Shared Legend & Cursor Readout */}
        {sliceData && (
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
              <span className="legend-item" style={{ fontWeight: 600, color: "var(--ink-primary)" }}>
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
                title="1. 腰中点 軌跡（X - Y）"
                xUnit="m"
                yUnit="m"
                xLabel="水平位置 X"
                yLabel="高さ Y"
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
                title="2. 腰中点 水平速度（Vx）"
                xUnit="s"
                yUnit="m/s"
                xLabel="時間"
                yLabel="Vx"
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
                title="3. 腰中点 鉛直速度（Vy）"
                xUnit="s"
                yUnit="m/s"
                xLabel="時間"
                yLabel="Vy"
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
      </main>
    </div>
  );
};
