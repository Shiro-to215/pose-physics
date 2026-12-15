import React, { useEffect, useState } from "react";
import type {
  CameraRole,
  NormalizationInspectResponse,
  PipelineConfig,
  TrialAnnotations,
  VideoDescriptor,
} from "../types/api";

const ROLE_SMOOTHING_PRESETS: Record<
  CameraRole,
  {
    label: string;
    desc: string;
    patch: Partial<PipelineConfig["smoothing"]>;
  }
> = {
  approach: {
    label: "助走向け (Whittaker 5次 10Hz)",
    desc: "一定の走ステップを滑らかに保ちつつ接地時の速度変化を追従",
    patch: {
      method: "weighted_whittaker",
      cutoff_hz: 10.0,
      whittaker_order: 3,
      whittaker_robust: false,
      whittaker_auto_gcv: false,
      use_body_group_cutoffs: false,
    },
  },
  takeoff: {
    label: "踏切向け (臨界減衰・部位別 10/14/18Hz)",
    desc: "接地衝撃でのオーバーシュートを防ぎつつ足首の高周波成分を保持",
    patch: {
      method: "critically_damped",
      cutoff_hz: 14.0,
      order: 4,
      winter_correction: true,
      use_body_group_cutoffs: true,
      group_cutoffs_hz: { trunk: 10.0, mid: 14.0, distal: 18.0 },
    },
  },
  flight: {
    label: "空中・着地向け (Whittaker 5次 8Hz)",
    desc: "放物線軌道を歪めず空中姿勢を滑らかに抽出",
    patch: {
      method: "weighted_whittaker",
      cutoff_hz: 8.0,
      whittaker_order: 3,
      whittaker_robust: false,
      whittaker_auto_gcv: false,
      use_body_group_cutoffs: false,
    },
  },
};

interface Step1InputViewProps {
  videos: VideoDescriptor[];
  normPath: string;
  config: PipelineConfig;
  annotationsByVideo: Record<string, TrialAnnotations>;
  onUpdateVideoRole: (poseDir: string, role: CameraRole) => void;
  dragTarget: "video" | "norm" | null;
  resolveWarnings: string[];
  onDismissWarnings: () => void;
  onAddVideoPaths: (paths: string[]) => Promise<void>;
  onToggleVideo: (poseDir: string, enabled: boolean) => void;
  onToggleAllVideos: (enabled: boolean) => void;
  onRemoveVideo: (poseDir: string) => void;
  onClearVideos: () => void;
  onNormPathChange: (path: string) => void;
  onConfigChange: (next: PipelineConfig) => void;
  onConvertUnifiedNpz: (
    calibPath: string | null,
    homoPath: string,
    outPath: string
  ) => Promise<void>;
  onNextStep: () => void;
}

export const Step1InputView: React.FC<Step1InputViewProps> = ({
  videos,
  normPath,
  config,
  annotationsByVideo,
  onUpdateVideoRole,
  dragTarget,
  resolveWarnings,
  onDismissWarnings,
  onAddVideoPaths,
  onToggleVideo,
  onToggleAllVideos,
  onRemoveVideo,
  onClearVideos,
  onNormPathChange,
  onConfigChange,
  onConvertUnifiedNpz,
  onNextStep,
}) => {
  const [showDetails, setShowDetails] = useState(false);
  const [inspectRes, setInspectRes] =
    useState<NormalizationInspectResponse | null>(null);
  const [inspectErr, setInspectErr] = useState<string | null>(null);
  const [inspectBusy, setInspectBusy] = useState(false);

  const [showConverter, setShowConverter] = useState(false);
  const [convCalib, setConvCalib] = useState("");
  const [convHomo, setConvHomo] = useState("");
  const [convOut, setConvOut] = useState("");
  const [convBusy, setConvBusy] = useState(false);
  const [convToast, setConvToast] = useState<string | null>(null);

  const enabledVideos = videos.filter((v) => v.enabled);
  const firstEnabled = enabledVideos[0] ?? null;
  const isMulti = videos.length >= 2;

  useEffect(() => {
    if (!window.pywebview?.api || !firstEnabled || !normPath.trim()) {
      setInspectRes(null);
      setInspectErr(null);
      return;
    }
    let cancelled = false;
    const timer = window.setTimeout(async () => {
      setInspectBusy(true);
      setInspectErr(null);
      try {
        const res = await window.pywebview!.api.inspect_normalization(
          firstEnabled.pose_dir,
          normPath.trim(),
          config
        );
        if (!cancelled) setInspectRes(res);
      } catch (err) {
        if (!cancelled) {
          setInspectRes(null);
          setInspectErr(err instanceof Error ? err.message : String(err));
        }
      } finally {
        if (!cancelled) setInspectBusy(false);
      }
    }, 180);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [
    firstEnabled?.pose_dir,
    normPath,
    config.normalize,
    config.preprocess,
  ]);

  const handlePickVideoFolder = async () => {
    const picked = await window.pywebview?.api.pick_pose_folder();
    if (picked) {
      await onAddVideoPaths([picked]);
    }
  };

  const handlePickNorm = async () => {
    const picked = await window.pywebview?.api.pick_norm_file();
    if (picked) onNormPathChange(picked);
  };

  const updateNorm = (patch: Partial<PipelineConfig["normalize"]>) =>
    onConfigChange({
      ...config,
      normalize: { ...config.normalize, ...patch },
    });

  const updatePre = (patch: Partial<PipelineConfig["preprocess"]>) =>
    onConfigChange({
      ...config,
      preprocess: { ...config.preprocess, ...patch },
    });

  const canAdvance =
    enabledVideos.length > 0 &&
    Boolean(normPath.trim()) &&
    !inspectErr &&
    !inspectBusy;

  const qc = inspectRes?.qc ?? null;
  const qcBadgeClass =
    qc?.status === "ok"
      ? "qc-ok"
      : qc?.status === "warn"
      ? "qc-warn"
      : "qc-err";
  const qcBadgeText =
    qc?.status === "ok" ? "良好" : qc?.status === "warn" ? "要確認" : "エラー";

  return (
    <div className="step1-page">
      <div className="step1-container">
        <div className="page-hero">
          <h1 className="page-title">解析データの準備</h1>
          <p className="page-subtitle">
            動画の骨格フォルダと正規化ファイルを選択してください。複数フォルダを指定すると自動で一括解析フローに切り替わります。
          </p>
        </div>

        {convToast && (
          <div className="toast-banner">
            <span>{convToast}</span>
            <button
              type="button"
              className="btn btn-sm btn-ghost"
              onClick={() => setConvToast(null)}
            >
              閉じる
            </button>
          </div>
        )}

        {/* 1. Video Folder Card */}
        <section className="notion-card" data-drop-target="video">
          <div className="notion-card-header">
            <h2 className="notion-card-title">動画フォルダ</h2>
            {videos.length > 0 && (
              <div className="input-with-btn">
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => void handlePickVideoFolder()}
                >
                  + フォルダを追加
                </button>
                <button
                  type="button"
                  className="btn btn-sm btn-ghost"
                  onClick={onClearVideos}
                >
                  クリア
                </button>
              </div>
            )}
          </div>

          {videos.length === 0 ? (
            <div
              className={`dropzone ${dragTarget === "video" ? "drag-over" : ""}`}
              onClick={() => void handlePickVideoFolder()}
            >
              <div className="dropzone-title">
                動画フォルダ（または親フォルダ）をドラッグ＆ドロップ
              </div>
              <div className="dropzone-sub">
                クリックして選択もできます。1件なら単一解析、親フォルダ／複数ドロップで複数解析へ自動分岐します。
              </div>
            </div>
          ) : !isMulti ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <div
                className={`dropzone compact ${dragTarget === "video" ? "drag-over" : ""}`}
                onClick={() => void handlePickVideoFolder()}
                title="クリックまたはドロップで変更・追加"
              >
                <div style={{ display: "flex", alignItems: "center", gap: 12, minWidth: 0 }}>
                  <span className="video-id-chip">{videos[0].id}</span>
                  <div style={{ minWidth: 0 }}>
                    <div className="dropzone-title" style={{ overflow: "hidden", textOverflow: "ellipsis" }}>
                      {videos[0].pose_dir}
                    </div>
                    <div className="dropzone-sub num">
                      {videos[0].camera_id ? `${videos[0].camera_id} / ` : ""}
                      {videos[0].fps.toFixed(1)} fps ・ {videos[0].total_frames} F ・{" "}
                      {videos[0].image_size[0]}×{videos[0].image_size[1]}
                    </div>
                  </div>
                </div>
                <span className="field-label">単一動画</span>
              </div>

              {(() => {
                const v0 = videos[0];
                const role: CameraRole =
                  annotationsByVideo[v0.pose_dir]?.camera_role ??
                  v0.inferred_role ??
                  "takeoff";
                const rec = ROLE_SMOOTHING_PRESETS[role];
                return (
                  <div
                    style={{
                      display: "flex",
                      flexWrap: "wrap",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: 10,
                      padding: "8px 12px",
                      borderRadius: 6,
                      background: "var(--bg-subtle, #F7F7F5)",
                      border: "1px solid var(--border-subtle, #E9E9E7)",
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      <span className="field-label" style={{ fontWeight: 600 }}>
                        動作役割（自動推定）:
                      </span>
                      <select
                        className="select-box"
                        style={{ width: "auto", minWidth: 130 }}
                        value={role}
                        onChange={(e) =>
                          onUpdateVideoRole(v0.pose_dir, e.target.value as CameraRole)
                        }
                      >
                        <option value="approach">助走</option>
                        <option value="takeoff">踏切</option>
                        <option value="flight">空中・着地</option>
                      </select>
                    </div>
                    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      <span className="field-label" title={rec.desc}>
                        推奨平滑化: {rec.label}
                      </span>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() =>
                          onConfigChange({
                            ...config,
                            smoothing: { ...config.smoothing, ...rec.patch },
                          })
                        }
                        title={rec.desc}
                      >
                        この役割の推奨平滑化を適用
                      </button>
                    </div>
                  </div>
                );
              })()}
            </div>
          ) : (
            <>
              <div className="callout-warn" role="note">
                <span style={{ fontWeight: 700, flexShrink: 0 }}>注意</span>
                <span>
                  複数の動画に同一の正規化および平滑化条件を適用するため、撮影位置・カメラ設定が一致する動画のみを指定してください。
                </span>
              </div>

              <div
                className={`video-list ${dragTarget === "video" ? "drag-over" : ""}`}
              >
                <div className="video-list-head">
                  <label className="checkbox-row">
                    <input
                      type="checkbox"
                      checked={enabledVideos.length === videos.length}
                      onChange={(e) => onToggleAllVideos(e.target.checked)}
                    />
                    <span>
                      対象動画 ({enabledVideos.length} / {videos.length})
                    </span>
                  </label>
                  <span>さらにフォルダをD&amp;Dして追加できます</span>
                </div>

                {videos.map((v) => (
                  <div
                    key={v.pose_dir}
                    className={`video-row ${v.enabled ? "" : "disabled-row"}`}
                  >
                    <label
                      className="checkbox-row"
                      style={{ flex: 1, minWidth: 0 }}
                    >
                      <input
                        type="checkbox"
                        checked={v.enabled}
                        onChange={(e) =>
                          onToggleVideo(v.pose_dir, e.target.checked)
                        }
                      />
                      <span className="video-id-chip">{v.id}</span>
                      <span
                        className="field-label"
                        style={{
                          overflow: "hidden",
                          textOverflow: "ellipsis",
                          whiteSpace: "nowrap",
                        }}
                        title={v.pose_dir}
                      >
                        {v.camera_id ? `${v.camera_id} ・ ` : ""}
                        {v.pose_dir}
                      </span>
                    </label>
                    <div className="input-with-btn">
                      <select
                        className="select-box"
                        style={{ width: "auto", padding: "2px 6px", fontSize: 12 }}
                        value={
                          annotationsByVideo[v.pose_dir]?.camera_role ??
                          v.inferred_role ??
                          "takeoff"
                        }
                        onChange={(e) =>
                          onUpdateVideoRole(v.pose_dir, e.target.value as CameraRole)
                        }
                        title="この動画の動作役割（助走 / 踏切 / 空中・着地）"
                      >
                        <option value="approach">助走</option>
                        <option value="takeoff">踏切</option>
                        <option value="flight">空中・着地</option>
                      </select>
                      <span className="field-label num">
                        {v.fps.toFixed(0)}fps / {v.total_frames}F
                      </span>
                      <button
                        type="button"
                        className="btn btn-sm btn-danger-ghost"
                        onClick={() => onRemoveVideo(v.pose_dir)}
                      >
                        削除
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </>
          )}

          {resolveWarnings.length > 0 && (
            <div className="error-box" style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 8 }}>
              <div>
                {resolveWarnings.map((w, i) => (
                  <div key={i}>{w}</div>
                ))}
              </div>
              <button
                type="button"
                className="btn btn-sm btn-ghost"
                onClick={onDismissWarnings}
              >
                閉じる
              </button>
            </div>
          )}
        </section>

        {/* 2. Normalization File Card */}
        <section className="notion-card" data-drop-target="norm">
          <div className="notion-card-header">
            <h2 className="notion-card-title">正規化ファイル (.npz / .npy)</h2>
            <button
              type="button"
              className="btn btn-sm btn-ghost"
              style={{ color: "var(--signal-primary)" }}
              onClick={() => setShowConverter(true)}
            >
              統合 .npz を作成
            </button>
          </div>

          <div
            className={`dropzone compact ${dragTarget === "norm" ? "drag-over" : ""}`}
            onClick={() => void handlePickNorm()}
          >
            <div style={{ minWidth: 0 }}>
              <div className="dropzone-title">
                {normPath
                  ? normPath.split(/[\\/]/).pop()
                  : "camera_norm.npz または homography_matrix.npy を選択"}
              </div>
              <div
                className="dropzone-sub num"
                style={{
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                }}
              >
                {normPath || "ファイルをここにドラッグ＆ドロップ、またはクリックして参照"}
              </div>
            </div>
            <button
              type="button"
              className="btn btn-sm"
              onClick={(e) => {
                e.stopPropagation();
                void handlePickNorm();
              }}
            >
              選択
            </button>
          </div>
        </section>

        {/* 3. Collapsible Normalization & Preprocess Detail Settings */}
        <section className="notion-card">
          <button
            type="button"
            className="accordion-toggle"
            onClick={() => setShowDetails((v) => !v)}
          >
            <div>
              <div className="notion-card-title">
                詳細設定（正規化・前処理パラメータ）
              </div>
              <div className="field-label">
                通常は既定値のままで問題ありません。歪み補正・地面高さ・欠損補間を変更する場合のみ開いてください。
              </div>
            </div>
            <span className="field-label" style={{ fontWeight: 600 }}>
              {showDetails ? "▲ 閉じる" : "▼ 開く"}
            </span>
          </button>

          {showDetails && (
            <div className="accordion-body">
              {/* Left column: Coordinate Normalization (4 items) */}
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <div className="section-title">座標正規化</div>
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={config.normalize.use_undistort}
                    onChange={(e) =>
                      updateNorm({ use_undistort: e.target.checked })
                    }
                  />
                  レンズ歪み補正を適用 (推奨)
                </label>
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={config.normalize.auto_flip_x_forward}
                    onChange={(e) =>
                      updateNorm({ auto_flip_x_forward: e.target.checked })
                    }
                  />
                  進行方向を +X に自動統一
                </label>

                <div className="field-row">
                  <span className="field-label">地面高さ (Y = 0 m)</span>
                  <select
                    className="select-box"
                    value={config.normalize.ground_y_mode}
                    onChange={(e) =>
                      updateNorm({
                        ground_y_mode: e.target
                          .value as PipelineConfig["normalize"]["ground_y_mode"],
                      })
                    }
                  >
                    <option value="auto_ankle_p5">
                      足首下位5%点を Y=0 に自動補正
                    </option>
                    <option value="board_origin">ボード原点をそのまま維持</option>
                    <option value="manual">手動オフセット指定 (m)</option>
                  </select>
                </div>

                {config.normalize.ground_y_mode === "manual" && (
                  <div className="field-row">
                    <span className="field-label">手動 Y オフセット [m]</span>
                    <input
                      type="number"
                      step="0.05"
                      className="input-text num"
                      value={config.normalize.manual_ground_y_m}
                      onChange={(e) =>
                        updateNorm({
                          manual_ground_y_m: Number(e.target.value) || 0,
                        })
                      }
                    />
                  </div>
                )}

                <div className="field-row">
                  <span className="field-label">時間軸 t = 0 の基準</span>
                  <select
                    className="select-box"
                    value={config.normalize.time_zero_mode}
                    onChange={(e) =>
                      updateNorm({
                        time_zero_mode: e.target
                          .value as PipelineConfig["normalize"]["time_zero_mode"],
                      })
                    }
                  >
                    <option value="video_start">動画の先頭フレーム (既定)</option>
                    <option value="detection_start">人物検出の開始フレーム</option>
                    <option value="custom_frame">指定フレーム番号</option>
                  </select>
                </div>

                {config.normalize.time_zero_mode === "custom_frame" && (
                  <div className="field-row">
                    <span className="field-label">基準フレーム番号</span>
                    <input
                      type="number"
                      min={0}
                      className="input-text num"
                      value={config.normalize.time_zero_frame}
                      onChange={(e) =>
                        updateNorm({
                          time_zero_frame: Math.max(
                            0,
                            Number(e.target.value) || 0
                          ),
                        })
                      }
                    />
                  </div>
                )}
              </div>

              {/* Right column: Preprocess Thresholds (6 items) */}
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <div className="section-title">前処理（外れ値除去・補間）</div>
                <div className="two-col">
                  <div className="field-row">
                    <span className="field-label">最小信頼度</span>
                    <input
                      type="number"
                      step="0.05"
                      min={0}
                      max={1}
                      className="input-text num"
                      value={config.preprocess.min_score}
                      onChange={(e) =>
                        updatePre({ min_score: Number(e.target.value) || 0 })
                      }
                    />
                  </div>
                  <div className="field-row">
                    <span className="field-label">Flip許容 [px]</span>
                    <input
                      type="number"
                      step="1"
                      min={0}
                      className="input-text num"
                      value={config.preprocess.max_flip_px}
                      onChange={(e) =>
                        updatePre({ max_flip_px: Number(e.target.value) || 0 })
                      }
                    />
                  </div>
                  <div className="field-row">
                    <span className="field-label">ジャンプ上限 [px]</span>
                    <input
                      type="number"
                      step="5"
                      min={0}
                      className="input-text num"
                      value={config.preprocess.max_jump_px}
                      onChange={(e) =>
                        updatePre({ max_jump_px: Number(e.target.value) || 0 })
                      }
                    />
                  </div>
                  <div className="field-row">
                    <span className="field-label">端除外マージン [px]</span>
                    <input
                      type="number"
                      step="5"
                      min={0}
                      className="input-text num"
                      value={config.preprocess.edge_margin_px}
                      onChange={(e) =>
                        updatePre({
                          edge_margin_px: Number(e.target.value) || 0,
                        })
                      }
                    />
                  </div>
                  <div className="field-row">
                    <span className="field-label">最大補間ギャップ [F]</span>
                    <input
                      type="number"
                      step="1"
                      min={0}
                      className="input-text num"
                      value={config.preprocess.max_gap_frames}
                      onChange={(e) =>
                        updatePre({
                          max_gap_frames: Math.max(
                            0,
                            Number(e.target.value) || 0
                          ),
                        })
                      }
                    />
                  </div>
                  <div className="field-row">
                    <span className="field-label">補間方法</span>
                    <select
                      className="select-box"
                      value={config.preprocess.interpolation}
                      onChange={(e) =>
                        updatePre({
                          interpolation: e.target
                            .value as PipelineConfig["preprocess"]["interpolation"],
                        })
                      }
                    >
                      <option value="linear">線形補間</option>
                      <option value="cubic">3次スプライン</option>
                    </select>
                  </div>
                </div>
              </div>
            </div>
          )}
        </section>

        {/* 4. Lightweight Normalization Check */}
        {inspectErr && <div className="error-box">{inspectErr}</div>}

        {qc && !inspectErr && (
          <div className="inspect-strip">
            <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
              <span className={`qc-badge ${qcBadgeClass}`}>
                正規化チェック: {qcBadgeText}
              </span>
              <span className="field-label num">
                代表 ({inspectRes?.trial_meta.trial_id}) ・{" "}
                {qc.pose_image_size[0]}×{qc.pose_image_size[1]} ・ 有効{" "}
                {qc.active_frame_count}F ・ 補間率{" "}
                {qc.interpolation_ratio_pct.toFixed(1)}%
              </span>
            </div>
            {qc.warnings.length > 0 && (
              <div style={{ fontSize: 12, color: "var(--qc-warn)" }}>
                {qc.warnings.join(" / ")}
              </div>
            )}
          </div>
        )}

        {/* Footer */}
        <div className="step1-footer">
          <span className="field-label">
            {enabledVideos.length === 0
              ? "動画フォルダと正規化ファイルを指定してください"
              : isMulti
              ? `対象: ${enabledVideos.length} / ${videos.length} 動画（複数モード）`
              : `対象: ${enabledVideos[0].id}（単一モード）`}
          </span>

          <button
            type="button"
            className="btn btn-primary btn-lg"
            disabled={!canAdvance}
            onClick={onNextStep}
          >
            {inspectBusy ? "検証中..." : "平滑化プレビューへ進む →"}
          </button>
        </div>
      </div>

      {/* Unified NPZ Converter Modal */}
      {showConverter && (
        <div
          className="modal-backdrop"
          onClick={() => setShowConverter(false)}
        >
          <div
            className="modal-dialog"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="modal-header">
              <span>既存ファイルから統合正規化 .npz を作成</span>
              <button
                type="button"
                className="btn btn-sm btn-ghost"
                onClick={() => setShowConverter(false)}
              >
                閉じる
              </button>
            </div>
            <div className="modal-body">
              <div className="field-row">
                <span className="field-label">
                  calibration.npz（任意: RMSE統合・整合チェック用）
                </span>
                <div className="input-with-btn">
                  <input
                    type="text"
                    className="input-text"
                    value={convCalib}
                    onChange={(e) => setConvCalib(e.target.value)}
                  />
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={async () => {
                      const p =
                        await window.pywebview?.api.pick_calib_file();
                      if (p) setConvCalib(p);
                    }}
                  >
                    選択
                  </button>
                </div>
              </div>
              <div className="field-row">
                <span className="field-label">
                  homography_matrix.npy（必須）
                </span>
                <div className="input-with-btn">
                  <input
                    type="text"
                    className="input-text"
                    value={convHomo}
                    onChange={(e) => setConvHomo(e.target.value)}
                  />
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={async () => {
                      const p = await window.pywebview?.api.pick_norm_file();
                      if (p) setConvHomo(p);
                    }}
                  >
                    選択
                  </button>
                </div>
              </div>
              <div className="field-row">
                <span className="field-label">保存先統合 .npz パス</span>
                <div className="input-with-btn">
                  <input
                    type="text"
                    className="input-text"
                    placeholder="例: .../camera_norm.npz"
                    value={convOut}
                    onChange={(e) => setConvOut(e.target.value)}
                  />
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={async () => {
                      const p =
                        await window.pywebview?.api.pick_save_npz_file();
                      if (p) setConvOut(p);
                    }}
                  >
                    保存先
                  </button>
                </div>
              </div>
            </div>
            <div className="modal-footer">
              <button
                type="button"
                className="btn"
                onClick={() => setShowConverter(false)}
              >
                キャンセル
              </button>
              <button
                type="button"
                className="btn btn-primary"
                disabled={!convHomo || !convOut || convBusy}
                onClick={async () => {
                  setConvBusy(true);
                  try {
                    await onConvertUnifiedNpz(
                      convCalib || null,
                      convHomo,
                      convOut
                    );
                    onNormPathChange(convOut);
                    setConvToast(`統合正規化ファイルを保存しました: ${convOut}`);
                    setShowConverter(false);
                  } finally {
                    setConvBusy(false);
                  }
                }}
              >
                {convBusy ? "変換中..." : "統合 .npz を生成して適用"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
