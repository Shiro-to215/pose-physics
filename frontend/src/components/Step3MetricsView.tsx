import React, { useCallback, useEffect, useState } from "react";
import type {
  AnalysisResponse,
  BatchRow,
  BatchStatus,
  MetricSpec,
  PipelineConfig,
  PresetItem,
  SkeletonMeta,
  VideoDescriptor,
} from "../types/api";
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
  onBackStep: () => void;
}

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
  onBackStep,
}) => {
  const enabledVideos = videos.filter((v) => v.enabled);
  const isMulti = enabledVideos.length >= 2;

  const [subView, setSubView] = useState<"individual" | "batch">("individual");
  const [presets, setPresets] = useState<PresetItem[]>([]);
  const [activePreset, setActivePreset] = useState("default");

  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(null);
  const [loading, setLoading] = useState(false);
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
    async (pDir: string, nPath: string, cfg: PipelineConfig) => {
      if (!window.pywebview?.api || !pDir.trim() || !nPath.trim()) return;
      setLoading(true);
      setError(null);
      try {
        const res = await window.pywebview.api.analyze_trial(
          pDir.trim(),
          nPath.trim(),
          cfg
        );
        setAnalysis(res);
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
    []
  );

  useEffect(() => {
    if (subView !== "individual" || !activeVideoDir || !normPath.trim()) return;
    const timer = window.setTimeout(() => {
      void runSingleAnalysis(activeVideoDir, normPath, config);
    }, 160);
    return () => window.clearTimeout(timer);
  }, [subView, activeVideoDir, normPath, config, runSingleAnalysis]);

  useEffect(() => {
    if (!batchStatus?.running) return;
    const timer = window.setInterval(async () => {
      const next = await window.pywebview?.api.get_batch_status();
      if (next) setBatchStatus(next);
    }, 350);
    return () => window.clearInterval(timer);
  }, [batchStatus?.running]);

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
        outputDir || null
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
      outputDir || null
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

  return (
    <div className="step3-shell">
      {/* Sub-header: View Toggle + Video Selector + Output Dir + Primary Export */}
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
          {/* Left Sidebar: Metrics Preset + Metrics List + SVG Options */}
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

          {/* Center: Waveforms */}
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

            <WaveformPanel
              analysis={analysis}
              loading={loading}
              error={error}
              cursorFrame={cursorFrame}
              onCursorFrameChange={setCursorFrame}
              highlightedMetricId={highlightedMetric?.spec_id ?? null}
              onSelectHighlight={setHighlightedMetricId}
              svgConfig={config.svg}
            />
          </main>

          {/* Right: Stick Figure Playback + QC */}
          <aside className="right-pane">
            <StickFigureStage
              analysis={analysis}
              skeletonMeta={skeletonMeta}
              cursorFrame={cursorFrame}
              onCursorFrameChange={setCursorFrame}
              highlightedMetric={highlightedMetric}
            />
            <QcPanel qc={analysis?.qc ?? null} />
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
                    {config.smoothing.method === "butterworth"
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
                    動画別 QC・解析サマリー ({batchStatus.rows.length} 件)
                  </h3>
                  <span className="field-label">
                    行をクリックすると「個別確認」で波形とスティックフィギュアを再生できます
                  </span>
                </div>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>ID</th>
                      <th className="num">有効F</th>
                      <th className="num">補間率</th>
                      <th className="num">ジャンプ除外</th>
                      <th className="num">端除外</th>
                      <th className="num">左下腿CV</th>
                      <th>状態</th>
                      <th>警告・エラー</th>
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
                          <td className="num">{r.active_frames ?? "-"}</td>
                          <td className="num">
                            {r.interpolation_ratio_pct !== undefined
                              ? `${r.interpolation_ratio_pct.toFixed(1)}%`
                              : "-"}
                          </td>
                          <td className="num">{r.jump_outlier_count ?? "-"}</td>
                          <td className="num">{r.edge_excluded_count ?? "-"}</td>
                          <td className="num">
                            {r.seg_left_shank_cv_pct !== null &&
                            r.seg_left_shank_cv_pct !== undefined
                              ? `${r.seg_left_shank_cv_pct.toFixed(1)}%`
                              : "-"}
                          </td>
                          <td>
                            <span className={`qc-badge ${badgeClass}`}>
                              {badgeText}
                            </span>
                          </td>
                          <td style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                            {r.error || r.warnings || "-"}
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
