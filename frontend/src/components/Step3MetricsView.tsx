import React, { useCallback, useEffect, useState } from "react";
import type {
  AnalysisResponse,
  BatchRow,
  BatchStatus,
  CameraRole,
  MetricSpec,
  PipelineConfig,
  PresetItem,
  SkeletonMeta,
  TrialAnnotations,
  VideoDescriptor,
} from "../types/api";
import { ApproachStepChart } from "./ApproachStepChart";
import { LongJumpPanel } from "./LongJumpPanel";
import { MetricBuilderModal } from "./MetricBuilderModal";
import { PresetSelector } from "./PresetSelector";
import { QcPanel } from "./QcPanel";
import { StickFigureStage } from "./StickFigureStage";
import { WaveformPanel } from "./WaveformPanel";

interface Step3MetricsViewProps {
  videos: VideoDescriptor[];
  activeVideoDir: string;
  onSelectActiveVideo: (poseDir: string) => void;
  normPath: string;
  outputDir: string;
  onOutputDirChange: (dir: string) => void;
  config: PipelineConfig;
  onConfigChange: (next: PipelineConfig) => void;
  skeletonMeta: SkeletonMeta | null;
  annotationsByVideo: Record<string, TrialAnnotations>;
  onUpdateAnnotations: (poseDir: string, ann: TrialAnnotations) => void;
  onBackStep: () => void;
}

const ROLE_LABELS: Record<CameraRole, string> = {
  approach: "助走",
  takeoff: "踏切",
  flight: "空中・着地",
};

export const Step3MetricsView: React.FC<Step3MetricsViewProps> = ({
  videos,
  activeVideoDir,
  onSelectActiveVideo,
  normPath,
  outputDir,
  onOutputDirChange,
  config,
  onConfigChange,
  skeletonMeta,
  annotationsByVideo,
  onUpdateAnnotations,
  onBackStep,
}) => {
  const enabledVideos = videos.filter((v) => v.enabled);
  const isMulti = enabledVideos.length >= 2;

  const [subView, setSubView] = useState<"individual" | "batch">("individual");
  const [rightTab, setRightTab] = useState<"events" | "qc">("events");
  const [presets, setPresets] = useState<PresetItem[]>([]);
  const [activePreset, setActivePreset] = useState("default");

  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [detecting, setDetecting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [cursorFrame, setCursorFrame] = useState(0);
  const [highlightedMetricId, setHighlightedMetricId] = useState<string | null>(
    config.metrics[0]?.id ?? null
  );

  const [builderKind, setBuilderKind] = useState<
    "three_point_angle" | "point_velocity" | null
  >(null);
  const [exporting, setExporting] = useState(false);
  const [exportMessage, setExportMessage] = useState<string | null>(null);

  const [batchStatus, setBatchStatus] = useState<BatchStatus | null>(null);
  const [batchStartError, setBatchStartError] = useState<string | null>(null);

  const activeAnn: TrialAnnotations | null =
    annotationsByVideo[activeVideoDir] ?? analysis?.annotations ?? null;

  useEffect(() => {
    window.pywebview?.api
      .list_metrics_presets()
      .then(setPresets)
      .catch(() => undefined);
  }, []);

  useEffect(() => {
    if (!isMulti && subView === "batch") {
      setSubView("individual");
    }
  }, [isMulti, subView]);

  const runSingleAnalysis = useCallback(
    async (
      pDir: string,
      nPath: string,
      cfg: PipelineConfig,
      ann: TrialAnnotations | null
    ) => {
      if (!window.pywebview?.api || !pDir.trim() || !nPath.trim()) return;
      setLoading(true);
      setError(null);
      try {
        const res = await window.pywebview.api.analyze_trial(
          pDir.trim(),
          nPath.trim(),
          cfg,
          ann
        );
        setAnalysis(res);
        if (
          res.annotations &&
          (!ann || (ann.events.length === 0 && ann.steps.length === 0))
        ) {
          onUpdateAnnotations(pDir, res.annotations);
        }
        setCursorFrame((prev) => {
          const lo = res.trial_meta.active_start;
          const hi = Math.max(lo, res.trial_meta.active_end - 1);
          if (prev < lo || prev > hi) return lo;
          return prev;
        });
      } catch (err) {
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        setLoading(false);
      }
    },
    [onUpdateAnnotations]
  );

  const storedAnnForActive = annotationsByVideo[activeVideoDir] ?? null;

  useEffect(() => {
    if (subView !== "individual" || !activeVideoDir || !normPath.trim()) return;
    const timer = window.setTimeout(() => {
      void runSingleAnalysis(
        activeVideoDir,
        normPath,
        config,
        storedAnnForActive
      );
    }, 140);
    return () => window.clearTimeout(timer);
  }, [subView, activeVideoDir, normPath, config, storedAnnForActive, runSingleAnalysis]);

  useEffect(() => {
    if (!batchStatus?.running) return;
    const timer = window.setInterval(async () => {
      const next = await window.pywebview?.api.get_batch_status();
      if (next) setBatchStatus(next);
    }, 350);
    return () => window.clearInterval(timer);
  }, [batchStatus?.running]);

  const handleRoleChange = async (nextRole: CameraRole) => {
    if (!window.pywebview?.api || !activeVideoDir || !normPath.trim()) return;
    setDetecting(true);
    try {
      const detected = await window.pywebview.api.detect_long_jump_events(
        activeVideoDir,
        normPath.trim(),
        config,
        nextRole,
        "ankle_y_min"
      );
      onUpdateAnnotations(activeVideoDir, {
        ...detected,
        crop_range: null,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setDetecting(false);
    }
  };

  const handleAutoDetect = async (stepMethod: "ankle_y_min" | "zeni") => {
    if (!window.pywebview?.api || !activeVideoDir || !normPath.trim()) return;
    setDetecting(true);
    try {
      const detected = await window.pywebview.api.detect_long_jump_events(
        activeVideoDir,
        normPath.trim(),
        config,
        activeAnn?.camera_role ?? null,
        stepMethod
      );
      onUpdateAnnotations(activeVideoDir, {
        ...detected,
        crop_range: activeAnn?.crop_range ?? null,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setDetecting(false);
    }
  };

  const handlePickOutput = async () => {
    const p = await window.pywebview?.api.pick_output_dir();
    if (p) onOutputDirChange(p);
  };

  const handleExportCurrent = async () => {
    if (!window.pywebview?.api || !activeVideoDir || !normPath) return;
    setExporting(true);
    setExportMessage(null);
    setError(null);
    try {
      const res = await window.pywebview.api.export_trial(
        activeVideoDir,
        normPath,
        config,
        outputDir || null,
        activeAnn
      );
      setExportMessage(
        `出力完了: ${res.output_dir} (SVG ${res.files.svgs.length}件, CSV ${res.files.csvs.length}件, config_used.json)`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setExporting(false);
    }
  };

  const handleStartBatch = async () => {
    if (!window.pywebview?.api) return;
    setBatchStartError(null);
    if (enabledVideos.length === 0 || !normPath.trim()) {
      setBatchStartError("対象動画と正規化ファイルを指定してください。");
      return;
    }
    const res = await window.pywebview.api.start_batch_videos(
      enabledVideos.map((v) => v.pose_dir),
      normPath.trim(),
      config,
      outputDir || null,
      annotationsByVideo,
      activeAnn?.camera_role ?? null
    );
    if (res && !res.started) {
      setBatchStartError(res.reason || "一括処理を開始できませんでした。");
      return;
    }
    const next = await window.pywebview.api.get_batch_status();
    if (next) setBatchStatus(next);
  };

  const handleSelectPreset = async (name: string) => {
    if (!window.pywebview?.api) return;
    try {
      const loaded = await window.pywebview.api.load_metrics_preset(name);
      setActivePreset(name);
      onConfigChange({
        ...config,
        metrics: loaded.metrics,
        svg: {
          ...config.svg,
          ...loaded.svg,
        },
      });
      if (loaded.metrics.length > 0) {
        setHighlightedMetricId(loaded.metrics[0].id);
      }
    } catch (err) {
      setError(String(err));
    }
  };

  const handleSavePreset = async (name: string) => {
    if (!window.pywebview?.api) return;
    const updated = await window.pywebview.api.save_metrics_preset(name, {
      preset_name: name,
      metrics: config.metrics,
      svg: {
        layout: config.svg.layout,
        style_preset: config.svg.style_preset,
        fonttype: config.svg.fonttype,
        show_interpolated_style: config.svg.show_interpolated_style,
      },
    });
    setPresets(updated);
    setActivePreset(name);
  };

  const handleDeletePreset = async (name: string) => {
    if (!window.pywebview?.api) return;
    const updated = await window.pywebview.api.delete_metrics_preset(name);
    setPresets(updated);
    setActivePreset("default");
  };

  const updateMetric = (idx: number, patch: Partial<MetricSpec>) => {
    const next = config.metrics.map((m, i) => (i === idx ? { ...m, ...patch } : m));
    onConfigChange({ ...config, metrics: next });
  };

  const deleteMetric = (idx: number) => {
    const next = config.metrics.filter((_, i) => i !== idx);
    onConfigChange({ ...config, metrics: next });
  };

  const addMetric = (spec: MetricSpec) => {
    onConfigChange({ ...config, metrics: [...config.metrics, spec] });
    setHighlightedMetricId(spec.id);
  };

  const setCropRange = (range: [number, number] | null) => {
    if (!activeAnn) return;
    onUpdateAnnotations(activeVideoDir, { ...activeAnn, crop_range: range });
  };

  const activeIdx = enabledVideos.findIndex(
    (v) => v.pose_dir === activeVideoDir
  );
  const currentVideo = activeIdx >= 0 ? enabledVideos[activeIdx] : enabledVideos[0];

  const highlightedMetric =
    analysis?.metrics.find((m) => m.spec_id === highlightedMetricId) ??
    analysis?.metrics[0] ??
    null;

  const batchPct =
    batchStatus && batchStatus.total > 0
      ? Math.round((batchStatus.done / batchStatus.total) * 100)
      : 0;

  const lj = analysis?.long_jump ?? null;
  const activeRole: CameraRole = activeAnn?.camera_role ?? "takeoff";
  const evMap = new Map(
    (activeAnn?.events ?? []).map((e) => [e.key, e.frame])
  );

  const renderLongJumpKpis = () => {
    if (!lj) return null;
    if (activeRole === "approach") {
      const a = lj.approach_summary;
      return (
        <div className="kpi-grid">
          <div className="kpi-card">
            <span className="kpi-label">検出ステップ数</span>
            <span className="kpi-val num">{a.step_count ?? 0} 歩</span>
          </div>
          <div className="kpi-card">
            <span className="kpi-label">最高ステップ速度</span>
            <span className="kpi-val num">
              {a.peak_step_vx_mps !== null && a.peak_step_vx_mps !== undefined
                ? `${a.peak_step_vx_mps.toFixed(2)} m/s`
                : "-"}
            </span>
          </div>
          <div className="kpi-card">
            <span className="kpi-label">最終ステップ速度</span>
            <span className="kpi-val num">
              {a.final_step_vx_mps !== null && a.final_step_vx_mps !== undefined
                ? `${a.final_step_vx_mps.toFixed(2)} m/s`
                : "-"}
            </span>
          </div>
          <div className="kpi-card">
            <span className="kpi-label">平均歩幅</span>
            <span className="kpi-val num">
              {a.mean_step_length_m !== null && a.mean_step_length_m !== undefined
                ? `${a.mean_step_length_m.toFixed(2)} m`
                : "-"}
            </span>
          </div>
        </div>
      );
    }

    if (activeRole === "takeoff") {
      const t = lj.takeoff_summary;
      return (
        <div className="kpi-grid">
          <div className="kpi-card">
            <span className="kpi-label">接地時間 ({t.takeoff_leg || "-"}脚)</span>
            <span className="kpi-val num">
              {t.contact_time_ms !== null && t.contact_time_ms !== undefined
                ? `${t.contact_time_ms.toFixed(1)} ms`
                : "-"}
            </span>
          </div>
          <div className="kpi-card">
            <span className="kpi-label">水平速度 Vx (TD → TO)</span>
            <span className="kpi-val num">
              {t.vx_td_mps !== null && t.vx_td_mps !== undefined && t.vx_to_mps !== null && t.vx_to_mps !== undefined
                ? `${t.vx_td_mps.toFixed(2)} → ${t.vx_to_mps.toFixed(2)}`
                : "-"}
            </span>
          </div>
          <div className="kpi-card">
            <span className="kpi-label">離地鉛直速度 Vy</span>
            <span className="kpi-val num">
              {t.vy_to_mps !== null && t.vy_to_mps !== undefined
                ? `${t.vy_to_mps.toFixed(2)} m/s`
                : "-"}
            </span>
          </div>
          <div className="kpi-card">
            <span className="kpi-label">投射角</span>
            <span className="kpi-val num">
              {t.takeoff_angle_deg !== null && t.takeoff_angle_deg !== undefined
                ? `${t.takeoff_angle_deg.toFixed(1)}°`
                : "-"}
            </span>
          </div>
          <div className="kpi-card">
            <span className="kpi-label">踏切膝角 (TD / 最小 / TO)</span>
            <span className="kpi-val num">
              {t.knee_angle_td_deg !== null &&
              t.knee_angle_td_deg !== undefined &&
              t.knee_angle_min_deg !== null &&
              t.knee_angle_min_deg !== undefined &&
              t.knee_angle_to_deg !== null &&
              t.knee_angle_to_deg !== undefined
                ? `${t.knee_angle_td_deg.toFixed(0)}/${t.knee_angle_min_deg.toFixed(0)}/${t.knee_angle_to_deg.toFixed(0)}°`
                : "-"}
            </span>
          </div>
        </div>
      );
    }

    const fl = lj.flight_summary;
    return (
      <div className="kpi-grid">
        <div className="kpi-card">
          <span className="kpi-label">最高到達点 (腰Y)</span>
          <span className="kpi-val num">
            {fl.apex_height_m !== null && fl.apex_height_m !== undefined
              ? `${fl.apex_height_m.toFixed(3)} m`
              : "-"}
          </span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">滞空時間</span>
          <span className="kpi-val num">
            {fl.flight_time_s !== null && fl.flight_time_s !== undefined
              ? `${fl.flight_time_s.toFixed(3)} s`
              : "-"}
          </span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">着地リーチ (踵−腰X)</span>
          <span className="kpi-val num">
            {fl.landing_reach_m !== null && fl.landing_reach_m !== undefined
              ? `${fl.landing_reach_m.toFixed(2)} m`
              : "-"}
          </span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">着地時 膝角</span>
          <span className="kpi-val num">
            {fl.landing_knee_angle_deg !== null && fl.landing_knee_angle_deg !== undefined
              ? `${fl.landing_knee_angle_deg.toFixed(1)}°`
              : "-"}
          </span>
        </div>
      </div>
    );
  };

  return (
    <div className="step3-shell">
      {/* Sub-header */}
      <div className="sub-header">
        <div className="sub-header-group">
          {isMulti && (
            <div className="mode-tabs" role="tablist">
              <button
                type="button"
                className={`mode-tab ${subView === "individual" ? "active" : ""}`}
                onClick={() => setSubView("individual")}
              >
                個別確認
              </button>
              <button
                type="button"
                className={`mode-tab ${subView === "batch" ? "active" : ""}`}
                onClick={() => setSubView("batch")}
              >
                一括出力・サマリー一覧 ({enabledVideos.length})
              </button>
            </div>
          )}

          {subView === "individual" && isMulti ? (
            <div className="input-with-btn">
              <button
                type="button"
                className="btn btn-sm"
                disabled={activeIdx <= 0}
                onClick={() =>
                  activeIdx > 0 &&
                  onSelectActiveVideo(enabledVideos[activeIdx - 1].pose_dir)
                }
              >
                &lt;
              </button>
              <select
                className="select-box-inline"
                value={activeVideoDir}
                onChange={(e) => onSelectActiveVideo(e.target.value)}
              >
                {enabledVideos.map((v) => (
                  <option key={v.pose_dir} value={v.pose_dir}>
                    {v.id}
                    {v.camera_id ? ` (${v.camera_id})` : ""}
                  </option>
                ))}
              </select>
              <button
                type="button"
                className="btn btn-sm"
                disabled={activeIdx < 0 || activeIdx >= enabledVideos.length - 1}
                onClick={() =>
                  activeIdx >= 0 &&
                  activeIdx < enabledVideos.length - 1 &&
                  onSelectActiveVideo(enabledVideos[activeIdx + 1].pose_dir)
                }
              >
                &gt;
              </button>
            </div>
          ) : (
            subView === "individual" &&
            currentVideo && (
              <span className="path-pill num">
                {currentVideo.id}
                {currentVideo.camera_id ? ` ・ ${currentVideo.camera_id}` : ""}
              </span>
            )
          )}

          {subView === "individual" && (
            <div className="input-with-btn">
              <span className="field-label">種別:</span>
              <select
                className="select-box-inline"
                value={activeRole}
                disabled={detecting}
                onChange={(e) => void handleRoleChange(e.target.value as CameraRole)}
              >
                <option value="approach">助走</option>
                <option value="takeoff">踏切</option>
                <option value="flight">空中・着地</option>
              </select>
            </div>
          )}
        </div>

        <div className="sub-header-group">
          <span className="field-label">出力先:</span>
          <span className="path-pill" title={outputDir}>
            {outputDir || "outputs/"}
          </span>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => void handlePickOutput()}
          >
            変更
          </button>

          {subView === "individual" ? (
            <button
              type="button"
              className="btn btn-primary"
              disabled={!analysis || exporting}
              onClick={() => void handleExportCurrent()}
            >
              {exporting ? "出力中..." : "SVGとCSVを出力"}
            </button>
          ) : (
            <button
              type="button"
              className="btn btn-primary"
              disabled={batchStatus?.running}
              onClick={() => void handleStartBatch()}
            >
              {batchStatus?.running
                ? "一括出力中..."
                : `全 ${enabledVideos.length} 動画を一括出力`}
            </button>
          )}
        </div>
      </div>

      {subView === "individual" ? (
        <div className="workbench-grid">
          {/* Left Sidebar */}
          <aside className="sidebar-pane">
            <PresetSelector
              title="物理量プリセット"
              presets={presets}
              activePreset={activePreset}
              placeholder="例: 踏切物理量セット"
              onSelect={(n) => void handleSelectPreset(n)}
              onSave={handleSavePreset}
              onDelete={handleDeletePreset}
            />

            <div className="section-block">
              <h3 className="section-title">算出物理量</h3>
              <div className="two-col">
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={!skeletonMeta}
                  onClick={() => setBuilderKind("three_point_angle")}
                >
                  + 3点角度
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={!skeletonMeta}
                  onClick={() => setBuilderKind("point_velocity")}
                >
                  + 速度
                </button>
              </div>

              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {config.metrics.map((m, idx) => (
                  <div
                    key={m.id}
                    className={`metric-item ${
                      highlightedMetricId === m.id ? "selected" : ""
                    }`}
                    onClick={() => setHighlightedMetricId(m.id)}
                    style={{ cursor: "pointer" }}
                  >
                    <label
                      style={{
                        display: "flex",
                        alignItems: "flex-start",
                        gap: 7,
                        flex: 1,
                        cursor: "pointer",
                      }}
                      onClick={(e) => e.stopPropagation()}
                    >
                      <input
                        type="checkbox"
                        checked={m.enabled}
                        onChange={(e) =>
                          updateMetric(idx, { enabled: e.target.checked })
                        }
                      />
                      <div>
                        <div style={{ fontWeight: 600, fontSize: 12.5 }}>
                          {m.label}
                        </div>
                        <div className="metric-item-meta">
                          {m.metric_type === "three_point_angle"
                            ? `${String(m.params.a)} / ${String(m.params.b)} / ${String(m.params.c)}`
                            : `点: ${String(m.params.point)}`}
                        </div>
                      </div>
                    </label>
                    <button
                      type="button"
                      className="btn btn-sm btn-danger-ghost"
                      onClick={(e) => {
                        e.stopPropagation();
                        deleteMetric(idx);
                      }}
                    >
                      削除
                    </button>
                  </div>
                ))}
              </div>
            </div>

            {/* Event Crop Range */}
            {activeAnn && analysis && (
              <div className="section-block">
                <h3 className="section-title">表示・SVG 切り出し範囲</h3>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
                  <button
                    type="button"
                    className={`btn btn-sm ${
                      activeAnn.crop_range === null ? "btn-primary" : ""
                    }`}
                    onClick={() => setCropRange(null)}
                  >
                    全体
                  </button>
                  {evMap.has("td") && evMap.has("to") && (
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() =>
                        setCropRange([
                          Math.max(0, evMap.get("td")! - 15),
                          Math.min(
                            analysis.trial_meta.total_frames - 1,
                            evMap.get("to")! + 15
                          ),
                        ])
                      }
                    >
                      TD〜TO周辺
                    </button>
                  )}
                  {evMap.has("pre_2") && evMap.has("to") && (
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() =>
                        setCropRange([evMap.get("pre_2")!, evMap.get("to")!])
                      }
                    >
                      2歩前〜TO
                    </button>
                  )}
                  {evMap.has("to") && evMap.has("landing") && (
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() =>
                        setCropRange([evMap.get("to")!, evMap.get("landing")!])
                      }
                    >
                      TO〜着地
                    </button>
                  )}
                </div>

                <div className="two-col">
                  <div className="field-row">
                    <span className="field-label">開始F</span>
                    <input
                      type="number"
                      className="input-text num"
                      value={
                        activeAnn.crop_range
                          ? activeAnn.crop_range[0]
                          : analysis.trial_meta.active_start
                      }
                      min={0}
                      onChange={(e) => {
                        const s = Math.max(0, Number(e.target.value) || 0);
                        const eVal = activeAnn.crop_range
                          ? activeAnn.crop_range[1]
                          : Math.max(s + 1, analysis.trial_meta.active_end - 1);
                        setCropRange([s, Math.max(s + 1, eVal)]);
                      }}
                    />
                  </div>
                  <div className="field-row">
                    <span className="field-label">終了F</span>
                    <input
                      type="number"
                      className="input-text num"
                      value={
                        activeAnn.crop_range
                          ? activeAnn.crop_range[1]
                          : Math.max(0, analysis.trial_meta.active_end - 1)
                      }
                      min={1}
                      onChange={(e) => {
                        const eVal = Math.max(1, Number(e.target.value) || 1);
                        const sVal = activeAnn.crop_range
                          ? activeAnn.crop_range[0]
                          : analysis.trial_meta.active_start;
                        setCropRange([Math.min(sVal, eVal - 1), eVal]);
                      }}
                    />
                  </div>
                </div>
              </div>
            )}

            <div className="section-block">
              <h3 className="section-title">SVG 出力設定</h3>
              <div className="field-row">
                <span className="field-label">レイアウト</span>
                <select
                  className="select-box"
                  value={config.svg.layout}
                  onChange={(e) =>
                    onConfigChange({
                      ...config,
                      svg: {
                        ...config.svg,
                        layout: e.target.value as PipelineConfig["svg"]["layout"],
                      },
                    })
                  }
                >
                  <option value="both">個別 + 縦スタック</option>
                  <option value="individual">個別のみ</option>
                  <option value="stacked">縦スタックのみ</option>
                </select>
              </div>
              <div className="two-col">
                <div className="field-row">
                  <span className="field-label">スタイル</span>
                  <select
                    className="select-box"
                    value={config.svg.style_preset}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        svg: {
                          ...config.svg,
                          style_preset: e.target
                            .value as PipelineConfig["svg"]["style_preset"],
                        },
                      })
                    }
                  >
                    <option value="poster">ポスター用</option>
                    <option value="paper">論文用</option>
                  </select>
                </div>
                <div className="field-row">
                  <span className="field-label">文字形式</span>
                  <select
                    className="select-box"
                    value={config.svg.fonttype}
                    onChange={(e) =>
                      onConfigChange({
                        ...config,
                        svg: {
                          ...config.svg,
                          fonttype: e.target
                            .value as PipelineConfig["svg"]["fonttype"],
                        },
                      })
                    }
                  >
                    <option value="none">文字編集可</option>
                    <option value="path">文字パス化</option>
                  </select>
                </div>
              </div>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={config.svg.show_interpolated_style}
                  onChange={(e) =>
                    onConfigChange({
                      ...config,
                      svg: {
                        ...config.svg,
                        show_interpolated_style: e.target.checked,
                      },
                    })
                  }
                />
                補間区間を破線・網掛け表示
              </label>
            </div>

            <div className="sidebar-footer">
              <button type="button" className="btn" onClick={onBackStep}>
                ← 平滑化へ戻る
              </button>
            </div>
          </aside>

          {/* Center: Long Jump KPI + Approach Step Chart + Waveforms */}
          <main className="center-pane">
            {exportMessage && (
              <div className="toast-banner">
                <span>{exportMessage}</span>
                <button
                  type="button"
                  className="btn btn-sm btn-ghost"
                  onClick={() => setExportMessage(null)}
                >
                  閉じる
                </button>
              </div>
            )}

            {renderLongJumpKpis()}

            {lj && lj.step_rows.length > 0 && (
              <ApproachStepChart
                rows={lj.step_rows}
                onJumpToFrame={setCursorFrame}
              />
            )}

            <WaveformPanel
              analysis={analysis}
              loading={loading}
              error={error}
              cursorFrame={cursorFrame}
              onCursorFrameChange={setCursorFrame}
              highlightedMetricId={highlightedMetric?.spec_id ?? null}
              onSelectHighlight={setHighlightedMetricId}
              svgConfig={config.svg}
              annotations={activeAnn}
            />
          </main>

          {/* Right: Stick Figure Playback + Event/QC Tabs */}
          <aside className="right-pane">
            <StickFigureStage
              analysis={analysis}
              skeletonMeta={skeletonMeta}
              cursorFrame={cursorFrame}
              onCursorFrameChange={setCursorFrame}
              highlightedMetric={highlightedMetric}
            />

            <div className="mode-tabs" style={{ width: "100%" }}>
              <button
                type="button"
                style={{ flex: 1 }}
                className={`mode-tab ${rightTab === "events" ? "active" : ""}`}
                onClick={() => setRightTab("events")}
              >
                イベント・ステップ
              </button>
              <button
                type="button"
                style={{ flex: 1 }}
                className={`mode-tab ${rightTab === "qc" ? "active" : ""}`}
                onClick={() => setRightTab("qc")}
              >
                品質診断 (QC)
              </button>
            </div>

            {rightTab === "events" && activeAnn ? (
              <LongJumpPanel
                annotations={activeAnn}
                longJump={lj}
                metrics={analysis?.metrics ?? []}
                cursorFrame={cursorFrame}
                totalFrames={analysis?.trial_meta.total_frames ?? 0}
                detecting={detecting}
                onAutoDetect={handleAutoDetect}
                onChangeAnnotations={(next) =>
                  onUpdateAnnotations(activeVideoDir, next)
                }
                onJumpToFrame={setCursorFrame}
              />
            ) : (
              <QcPanel qc={analysis?.qc ?? null} />
            )}
          </aside>
        </div>
      ) : (
        /* Multi-Video Batch Summary & Export View */
        <div className="batch-container">
          <div className="batch-inner">
            <div className="notion-card">
              <div className="notion-card-header">
                <div>
                  <h2 className="notion-card-title">
                    一括算出・サマリー一覧 ({enabledVideos.length} 動画)
                  </h2>
                  <div className="field-label">
                    適用フィルタ: {config.smoothing.method} (
                    {config.smoothing.method === "butterworth" ||
                    config.smoothing.method === "weighted_whittaker"
                      ? `${config.smoothing.cutoff_hz} Hz`
                      : `${config.smoothing.window_ms} ms`}
                    ) ・ 有効物理量{" "}
                    {config.metrics.filter((m) => m.enabled).length} 項目
                  </div>
                </div>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={batchStatus?.running}
                  onClick={() => void handleStartBatch()}
                >
                  {batchStatus?.running
                    ? "一括出力中..."
                    : `全 ${enabledVideos.length} 動画を一括出力`}
                </button>
              </div>

              {batchStartError && (
                <div className="error-box">{batchStartError}</div>
              )}

              {batchStatus && (batchStatus.running || batchStatus.total > 0) && (
                <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      fontSize: 12.5,
                    }}
                  >
                    <span>
                      {batchStatus.running
                        ? `処理中: ${batchStatus.current_trial}`
                        : `完了: ${batchStatus.output_dir} に batch_summary.csv と各動画の SVG / CSV を出力しました`}
                    </span>
                    <span className="num">
                      {batchStatus.done} / {batchStatus.total} ({batchPct}%)
                    </span>
                  </div>
                  <div className="progress-track">
                    <div
                      className="progress-fill"
                      style={{ width: `${batchPct}%` }}
                    />
                  </div>
                  {batchStatus.error && (
                    <div className="error-box">{batchStatus.error}</div>
                  )}
                </div>
              )}
            </div>

            {batchStatus && batchStatus.rows.length > 0 && (
              <div className="notion-card">
                <div className="notion-card-header">
                  <h3 className="notion-card-title">
                    動画別 走り幅跳び・QCサマリー ({batchStatus.rows.length} 件)
                  </h3>
                  <span className="field-label">
                    行をクリックすると「個別確認」で波形とイベント微調整を行えます
                  </span>
                </div>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>ID</th>
                      <th>種別</th>
                      <th className="num">歩数 / 接地</th>
                      <th className="num">最高Vx / 離地Vx</th>
                      <th className="num">投射角 / 最高点</th>
                      <th className="num">補間率</th>
                      <th>状態</th>
                      <th>操作</th>
                    </tr>
                  </thead>
                  <tbody>
                    {batchStatus.rows.map((r: BatchRow) => {
                      const badgeClass =
                        r.status === "ok"
                          ? "qc-ok"
                          : r.status === "warn"
                          ? "qc-warn"
                          : "qc-err";
                      const badgeText =
                        r.status === "ok"
                          ? "良好"
                          : r.status === "warn"
                          ? "要確認"
                          : "エラー";
                      const roleJa =
                        r.lj_role && r.lj_role in ROLE_LABELS
                          ? ROLE_LABELS[r.lj_role as CameraRole]
                          : "-";
                      const col3 =
                        r.lj_role === "approach" && r.lj_step_count
                          ? `${r.lj_step_count}歩`
                          : r.lj_contact_time_ms !== null &&
                            r.lj_contact_time_ms !== undefined
                          ? `${r.lj_contact_time_ms.toFixed(1)} ms`
                          : "-";
                      const col4 =
                        r.lj_role === "approach" && r.lj_peak_step_vx_mps
                          ? `${r.lj_peak_step_vx_mps.toFixed(2)} m/s`
                          : r.lj_vx_to_mps !== null &&
                            r.lj_vx_to_mps !== undefined
                          ? `${r.lj_vx_to_mps.toFixed(2)} m/s`
                          : "-";
                      const col5 =
                        r.lj_takeoff_angle_deg !== null &&
                        r.lj_takeoff_angle_deg !== undefined
                          ? `${r.lj_takeoff_angle_deg.toFixed(1)}°`
                          : r.lj_apex_height_m !== null &&
                            r.lj_apex_height_m !== undefined
                          ? `${r.lj_apex_height_m.toFixed(2)} m`
                          : "-";

                      return (
                        <tr
                          key={`${r.trial_id}_${r.pose_dir}`}
                          className="clickable-row"
                          onClick={() => {
                            onSelectActiveVideo(r.pose_dir);
                            setSubView("individual");
                          }}
                        >
                          <td className="num" style={{ fontWeight: 700 }}>
                            {r.trial_id}
                          </td>
                          <td>{roleJa}</td>
                          <td className="num">{col3}</td>
                          <td className="num">{col4}</td>
                          <td className="num">{col5}</td>
                          <td className="num">
                            {r.interpolation_ratio_pct !== undefined
                              ? `${r.interpolation_ratio_pct.toFixed(1)}%`
                              : "-"}
                          </td>
                          <td>
                            <span className={`qc-badge ${badgeClass}`}>
                              {badgeText}
                            </span>
                          </td>
                          <td>
                            <button
                              type="button"
                              className="btn btn-sm"
                              onClick={(e) => {
                                e.stopPropagation();
                                onSelectActiveVideo(r.pose_dir);
                                setSubView("individual");
                              }}
                            >
                              波形・再生
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}

      {builderKind && skeletonMeta && (
        <MetricBuilderModal
          kind={builderKind}
          skeletonMeta={skeletonMeta}
          onClose={() => setBuilderKind(null)}
          onAdd={addMetric}
        />
      )}
    </div>
  );
};
