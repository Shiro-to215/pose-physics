import React, { useState } from "react";
import type {
  CameraRole,
  LongJumpAnalysisPayload,
  LongJumpEvent,
  MetricResultPayload,
  TrialAnnotations,
} from "../types/api";

interface LongJumpPanelProps {
  annotations: TrialAnnotations;
  longJump: LongJumpAnalysisPayload | null;
  metrics: MetricResultPayload[];
  cursorFrame: number;
  totalFrames: number;
  detecting: boolean;
  onAutoDetect: (stepMethod: "ankle_y_min" | "zeni") => Promise<void>;
  onChangeAnnotations: (next: TrialAnnotations) => void;
  onJumpToFrame: (frame: number) => void;
}

const ROLE_EVENT_SLOTS: Record<CameraRole, { key: string; label: string }[]> = {
  approach: [
    { key: "start_run", label: "助走計測開始" },
    { key: "board", label: "踏切付近" },
  ],
  takeoff: [
    { key: "pre_2", label: "2歩前接地" },
    { key: "pre_1", label: "1歩前接地" },
    { key: "td", label: "踏切接地 (TD)" },
    { key: "to", label: "踏切離地 (TO)" },
  ],
  flight: [
    { key: "to", label: "離地 (TO)" },
    { key: "apex", label: "最高点 (Apex)" },
    { key: "landing", label: "着地 (Landing)" },
  ],
};

export const LongJumpPanel: React.FC<LongJumpPanelProps> = ({
  annotations,
  longJump,
  metrics,
  cursorFrame,
  totalFrames,
  detecting,
  onAutoDetect,
  onChangeAnnotations,
  onJumpToFrame,
}) => {
  const [stepMethod, setStepMethod] = useState<"ankle_y_min" | "zeni">("ankle_y_min");
  const [customLabel, setCustomLabel] = useState("");
  const [newStepFoot, setNewStepFoot] = useState<"L" | "R">("L");

  const slots = ROLE_EVENT_SLOTS[annotations.camera_role];
  const slotKeys = new Set(slots.map((s) => s.key));
  const customEvents = annotations.events.filter((e) => !slotKeys.has(e.key));

  const setEventFrame = (key: string, label: string, frame: number | null) => {
    const filtered = annotations.events.filter((e) => e.key !== key);
    if (frame === null || Number.isNaN(frame)) {
      onChangeAnnotations({ ...annotations, events: filtered });
      return;
    }
    const clamped = Math.max(0, Math.min(Math.max(0, totalFrames - 1), Math.round(frame)));
    const nextEvents: LongJumpEvent[] = [...filtered, { key, label, frame: clamped }].sort(
      (a, b) => a.frame - b.frame
    );
    onChangeAnnotations({ ...annotations, events: nextEvents });
  };

  const addCustomEvent = () => {
    const lbl = customLabel.trim() || `F${cursorFrame}`;
    const key = `ev_${Date.now().toString(36)}`;
    setEventFrame(key, lbl, cursorFrame);
    setCustomLabel("");
  };

  const addStepAtCursor = () => {
    const clamped = Math.max(0, Math.min(Math.max(0, totalFrames - 1), cursorFrame));
    const nextSteps = [
      ...annotations.steps.filter((s) => s.frame !== clamped),
      { frame: clamped, foot: newStepFoot },
    ].sort((a, b) => a.frame - b.frame);
    onChangeAnnotations({ ...annotations, steps: nextSteps });
    setNewStepFoot((prev) => (prev === "L" ? "R" : "L"));
  };

  const updateStep = (idx: number, patch: { frame?: number; foot?: "L" | "R" }) => {
    const nextSteps = annotations.steps
      .map((s, i) => (i === idx ? { ...s, ...patch } : s))
      .sort((a, b) => a.frame - b.frame);
    onChangeAnnotations({ ...annotations, steps: nextSteps });
  };

  const removeStep = (idx: number) => {
    onChangeAnnotations({
      ...annotations,
      steps: annotations.steps.filter((_, i) => i !== idx),
    });
  };

  const snapshots = longJump?.event_snapshots ?? [];
  const previewMetricCols = metrics.slice(0, 3).map((m) => {
    const s0 = m.series[0];
    const colKey = m.series.length === 1 ? m.spec_id : `${m.spec_id}_${s0?.key}`;
    return {
      key: colKey,
      title: m.label,
      unit: s0?.unit ?? "",
    };
  });

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      {/* Auto-detect controls */}
      <div className="section-block">
        <div className="section-title">
          <span>自動検出・イベント管理</span>
        </div>
        {annotations.camera_role === "approach" && (
          <div className="field-row">
            <span className="field-label">ステップ検出アルゴリズム</span>
            <select
              className="select-box"
              value={stepMethod}
              onChange={(e) =>
                setStepMethod(e.target.value as "ankle_y_min" | "zeni")
              }
            >
              <option value="ankle_y_min">足首 Y 極小点 (標準)</option>
              <option value="zeni">Zeni法 (足首-腰 相対X極大)</option>
            </select>
          </div>
        )}
        <button
          type="button"
          className="btn btn-primary btn-sm"
          disabled={detecting}
          onClick={() => void onAutoDetect(stepMethod)}
        >
          {detecting ? "検出中..." : "現在動画からイベントを自動検出"}
        </button>
      </div>

      {/* Event marker slots */}
      <div className="section-block">
        <div className="section-title">
          <span>基準イベントフレーム</span>
          <span className="field-label num">現在: F{cursorFrame}</span>
        </div>

        {slots.map((slot) => {
          const found = annotations.events.find((e) => e.key === slot.key);
          return (
            <div
              key={slot.key}
              style={{
                display: "flex",
                alignItems: "center",
                gap: 5,
                fontSize: 12,
              }}
            >
              <span
                style={{
                  flex: 1,
                  minWidth: 0,
                  fontWeight: 500,
                  color: "var(--ink-primary)",
                }}
              >
                {slot.label}
              </span>
              <input
                type="number"
                className="input-text num"
                style={{ width: 64, padding: "4px 6px" }}
                placeholder="-"
                min={0}
                max={Math.max(0, totalFrames - 1)}
                value={found ? found.frame : ""}
                onChange={(e) => {
                  const v = e.target.value;
                  setEventFrame(slot.key, slot.label, v === "" ? null : Number(v));
                }}
              />
              <button
                type="button"
                className="btn btn-sm"
                title="再生位置のフレームをセット"
                onClick={() => setEventFrame(slot.key, slot.label, cursorFrame)}
              >
                現在F
              </button>
              {found && (
                <>
                  <button
                    type="button"
                    className="btn btn-sm btn-ghost"
                    title="このフレームへ移動"
                    onClick={() => onJumpToFrame(found.frame)}
                  >
                    移動
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm btn-danger-ghost"
                    onClick={() => setEventFrame(slot.key, slot.label, null)}
                  >
                    ×
                  </button>
                </>
              )}
            </div>
          );
        })}

        {customEvents.map((ev) => (
          <div
            key={ev.key}
            style={{
              display: "flex",
              alignItems: "center",
              gap: 5,
              fontSize: 12,
            }}
          >
            <span style={{ flex: 1, minWidth: 0 }}>{ev.label}</span>
            <span className="num field-label">F{ev.frame}</span>
            <button
              type="button"
              className="btn btn-sm btn-ghost"
              onClick={() => onJumpToFrame(ev.frame)}
            >
              移動
            </button>
            <button
              type="button"
              className="btn btn-sm btn-danger-ghost"
              onClick={() => setEventFrame(ev.key, ev.label, null)}
            >
              ×
            </button>
          </div>
        ))}

        <div className="input-with-btn" style={{ marginTop: 4 }}>
          <input
            type="text"
            className="input-text"
            placeholder="任意マーカー名 (例: 中間点)"
            value={customLabel}
            onChange={(e) => setCustomLabel(e.target.value)}
          />
          <button type="button" className="btn btn-sm" onClick={addCustomEvent}>
            + 追加
          </button>
        </div>
      </div>

      {/* Approach Step Contacts */}
      {(annotations.camera_role === "approach" || annotations.steps.length > 0) && (
        <div className="section-block">
          <div className="section-title">
            <span>接地ステップ一覧 ({annotations.steps.length}点)</span>
          </div>

          <div className="input-with-btn">
            <select
              className="select-box-inline"
              value={newStepFoot}
              onChange={(e) => setNewStepFoot(e.target.value as "L" | "R")}
            >
              <option value="L">左 (L)</option>
              <option value="R">右 (R)</option>
            </select>
            <button
              type="button"
              className="btn btn-sm"
              style={{ flex: 1 }}
              onClick={addStepAtCursor}
            >
              + 現在F (F{cursorFrame}) を接地追加
            </button>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            {annotations.steps.map((s, idx) => (
              <div
                key={`${s.frame}-${idx}`}
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 5,
                  fontSize: 12,
                }}
              >
                <span className="num" style={{ width: 26, fontWeight: 600 }}>
                  S{idx + 1}
                </span>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() =>
                    updateStep(idx, { foot: s.foot === "L" ? "R" : "L" })
                  }
                >
                  {s.foot}
                </button>
                <input
                  type="number"
                  className="input-text num"
                  style={{ width: 64, padding: "3px 6px" }}
                  value={s.frame}
                  min={0}
                  max={Math.max(0, totalFrames - 1)}
                  onChange={(e) =>
                    updateStep(idx, { frame: Number(e.target.value) || 0 })
                  }
                />
                <button
                  type="button"
                  className="btn btn-sm btn-ghost"
                  onClick={() => onJumpToFrame(s.frame)}
                >
                  移動
                </button>
                <button
                  type="button"
                  className="btn btn-sm btn-danger-ghost"
                  onClick={() => removeStep(idx)}
                >
                  ×
                </button>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Event Snapshot Table */}
      {snapshots.length > 0 && previewMetricCols.length > 0 && (
        <div className="section-block">
          <div className="section-title">イベント瞬間の物理量</div>
          <table className="data-table">
            <thead>
              <tr>
                <th>イベント</th>
                <th className="num">F</th>
                {previewMetricCols.map((c) => (
                  <th key={c.key} className="num">
                    {c.title}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {snapshots.map((ev) => (
                <tr
                  key={ev.key}
                  className="clickable-row"
                  onClick={() => onJumpToFrame(ev.frame)}
                >
                  <td>{ev.label}</td>
                  <td className="num">{ev.frame}</td>
                  {previewMetricCols.map((c) => {
                    const v = ev.values[c.key];
                    return (
                      <td key={c.key} className="num">
                        {v !== null && v !== undefined ? v.toFixed(1) : "-"}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
