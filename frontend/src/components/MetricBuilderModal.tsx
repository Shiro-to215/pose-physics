import React, { useState } from "react";
import type { MetricSpec, SkeletonMeta } from "../types/api";

interface MetricBuilderModalProps {
  kind: "three_point_angle" | "point_velocity";
  skeletonMeta: SkeletonMeta;
  onClose: () => void;
  onAdd: (spec: MetricSpec) => void;
}

const CANONICAL_POS: Record<string, [number, number]> = {
  nose: [110, 26],
  left_eye: [118, 20],
  right_eye: [102, 20],
  left_ear: [126, 26],
  right_ear: [94, 26],
  left_shoulder: [142, 62],
  right_shoulder: [78, 62],
  left_elbow: [164, 102],
  right_elbow: [56, 102],
  left_wrist: [176, 144],
  right_wrist: [44, 144],
  left_hip: [130, 142],
  right_hip: [90, 142],
  left_knee: [136, 198],
  right_knee: [84, 198],
  left_ankle: [140, 252],
  right_ankle: [80, 252],
  mid_shoulder: [110, 62],
  mid_hip: [110, 142],
  mid_ankle: [110, 252],
};

export const MetricBuilderModal: React.FC<MetricBuilderModalProps> = ({
  kind,
  skeletonMeta,
  onClose,
  onAdd,
}) => {
  const [slot, setSlot] = useState<"a" | "b" | "c">("a");
  const [pointA, setPointA] = useState("left_hip");
  const [pointB, setPointB] = useState("left_knee");
  const [pointC, setPointC] = useState("left_ankle");
  const [angleMode, setAngleMode] = useState<"interior" | "flexion" | "signed">("interior");

  const [velPoint, setVelPoint] = useState("mid_hip");
  const [velComps, setVelComps] = useState<string[]>(["vx", "vy", "speed"]);
  const [velDiff, setVelDiff] = useState<"central" | "savgol">("central");
  const [customLabel, setCustomLabel] = useState("");

  const allPointOptions = [
    ...skeletonMeta.keypoint_names.map((name, i) => ({
      name,
      label: `${skeletonMeta.keypoint_names_ja[i]} (${name})`,
    })),
    ...skeletonMeta.virtual_points.map((vp) => ({
      name: vp.name,
      label: `${vp.label_ja} (${vp.name})`,
    })),
  ];

  const getJaLabel = (name: string): string => {
    const idx = skeletonMeta.keypoint_names.indexOf(name);
    if (idx >= 0) return skeletonMeta.keypoint_names_ja[idx];
    const vp = skeletonMeta.virtual_points.find((v) => v.name === name);
    if (vp) return vp.label_ja;
    const ax = skeletonMeta.reference_axes.find((r) => r.name === name);
    if (ax) return ax.label_ja;
    return name;
  };

  const defaultLabel =
    kind === "three_point_angle"
      ? `${getJaLabel(pointA)}-${getJaLabel(pointB)}-${getJaLabel(pointC)}角`
      : `${getJaLabel(velPoint)}速度`;

  const handlePointClick = (name: string) => {
    if (kind === "point_velocity") {
      setVelPoint(name);
      return;
    }
    if (slot === "a") {
      setPointA(name);
      setSlot("b");
    } else if (slot === "b") {
      setPointB(name);
      setSlot("c");
    } else {
      setPointC(name);
    }
  };

  const handleSubmit = () => {
    const label = customLabel.trim() || defaultLabel;
    const uid = `${kind === "three_point_angle" ? "ang" : "vel"}_${Date.now().toString(36)}`;
    if (kind === "three_point_angle") {
      onAdd({
        id: uid,
        metric_type: "three_point_angle",
        label,
        enabled: true,
        params: { a: pointA, b: pointB, c: pointC, mode: angleMode },
      });
    } else {
      onAdd({
        id: uid,
        metric_type: "point_velocity",
        label,
        enabled: true,
        params: {
          point: velPoint,
          components: velComps.length > 0 ? velComps : ["vx", "vy", "speed"],
          diff_method: velDiff,
        },
      });
    }
    onClose();
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-dialog" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <span>
            {kind === "three_point_angle"
              ? "3点角度 / セグメント角を追加"
              : "速度指標を追加"}
          </span>
          <button type="button" className="btn btn-sm btn-ghost" onClick={onClose}>
            閉じる
          </button>
        </div>

        <div className="modal-body">
          <div style={{ display: "grid", gridTemplateColumns: "230px 1fr", gap: 14 }}>
            {/* Interactive canonical skeleton diagram */}
            <div
              style={{
                border: "1px solid var(--border-hairline)",
                borderRadius: 8,
                padding: 10,
                background: "var(--bg-surface)",
              }}
            >
              <div className="field-label" style={{ marginBottom: 4 }}>
                図の関節をクリックして選択
              </div>
              <svg viewBox="0 0 220 272" width="100%" style={{ background: "#FFFFFF", borderRadius: 3 }}>
                {skeletonMeta.skeleton_edges.map(([i, j], idx) => {
                  const n1 = skeletonMeta.keypoint_names[i];
                  const n2 = skeletonMeta.keypoint_names[j];
                  const p1 = CANONICAL_POS[n1];
                  const p2 = CANONICAL_POS[n2];
                  if (!p1 || !p2) return null;
                  return (
                    <line
                      key={idx}
                      x1={p1[0]}
                      y1={p1[1]}
                      x2={p2[0]}
                      y2={p2[1]}
                      stroke="#D3D3CE"
                      strokeWidth={2}
                    />
                  );
                })}

                {/* Preview angle lines */}
                {kind === "three_point_angle" && CANONICAL_POS[pointA] && CANONICAL_POS[pointB] && (
                  <>
                    <line
                      x1={CANONICAL_POS[pointB][0]}
                      y1={CANONICAL_POS[pointB][1]}
                      x2={CANONICAL_POS[pointA][0]}
                      y2={CANONICAL_POS[pointA][1]}
                      stroke="#D44C47"
                      strokeWidth={2.5}
                    />
                    {CANONICAL_POS[pointC] && (
                      <line
                        x1={CANONICAL_POS[pointB][0]}
                        y1={CANONICAL_POS[pointB][1]}
                        x2={CANONICAL_POS[pointC][0]}
                        y2={CANONICAL_POS[pointC][1]}
                        stroke="#D44C47"
                        strokeWidth={2.5}
                      />
                    )}
                  </>
                )}

                {Object.entries(CANONICAL_POS).map(([name, [cx, cy]]) => {
                  const isSelected =
                    kind === "point_velocity"
                      ? velPoint === name
                      : pointA === name || pointB === name || pointC === name;
                  const isVertex = kind === "three_point_angle" && pointB === name;
                  const isVirtual = name.startsWith("mid_");
                  return (
                    <g
                      key={name}
                      style={{ cursor: "pointer" }}
                      onClick={() => handlePointClick(name)}
                    >
                      <circle
                        cx={cx}
                        cy={cy}
                        r={isSelected ? 6.5 : isVirtual ? 5 : 4.5}
                        fill={
                          isVertex
                            ? "#D44C47"
                            : isSelected
                            ? "#2383E2"
                            : isVirtual
                            ? "#EEF6FD"
                            : "#FFFFFF"
                        }
                        stroke={isSelected ? "#37352F" : "#2383E2"}
                        strokeWidth={1.6}
                      />
                      <title>{getJaLabel(name)}</title>
                    </g>
                  );
                })}
              </svg>
            </div>

            {/* Dropdown & parameters */}
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {kind === "three_point_angle" ? (
                <>
                  <div className="field-row">
                    <span className="field-label">
                      点 A（始点）
                      <button
                        type="button"
                        className={`btn btn-sm ${slot === "a" ? "btn-primary" : "btn-ghost"}`}
                        style={{ marginLeft: 8 }}
                        onClick={() => setSlot("a")}
                      >
                        図から選択
                      </button>
                    </span>
                    <select
                      className="select-box"
                      value={pointA}
                      onChange={(e) => setPointA(e.target.value)}
                    >
                      {allPointOptions.map((o) => (
                        <option key={o.name} value={o.name}>
                          {o.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="field-row">
                    <span className="field-label">
                      点 B（頂点・角度の中心）
                      <button
                        type="button"
                        className={`btn btn-sm ${slot === "b" ? "btn-primary" : "btn-ghost"}`}
                        style={{ marginLeft: 8 }}
                        onClick={() => setSlot("b")}
                      >
                        図から選択
                      </button>
                    </span>
                    <select
                      className="select-box"
                      value={pointB}
                      onChange={(e) => setPointB(e.target.value)}
                    >
                      {allPointOptions.map((o) => (
                        <option key={o.name} value={o.name}>
                          {o.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="field-row">
                    <span className="field-label">
                      点 C（終点または基準軸）
                      <button
                        type="button"
                        className={`btn btn-sm ${slot === "c" ? "btn-primary" : "btn-ghost"}`}
                        style={{ marginLeft: 8 }}
                        onClick={() => setSlot("c")}
                      >
                        図から選択
                      </button>
                    </span>
                    <select
                      className="select-box"
                      value={pointC}
                      onChange={(e) => setPointC(e.target.value)}
                    >
                      <optgroup label="基準軸 (2点セグメント角)">
                        {skeletonMeta.reference_axes.map((ax) => (
                          <option key={ax.name} value={ax.name}>
                            {ax.label_ja} ({ax.name})
                          </option>
                        ))}
                      </optgroup>
                      <optgroup label="身体関節・仮想点">
                        {allPointOptions.map((o) => (
                          <option key={o.name} value={o.name}>
                            {o.label}
                          </option>
                        ))}
                      </optgroup>
                    </select>
                  </div>

                  <div className="field-row">
                    <span className="field-label">角度定義</span>
                    <select
                      className="select-box"
                      value={angleMode}
                      onChange={(e) =>
                        setAngleMode(e.target.value as "interior" | "flexion" | "signed")
                      }
                    >
                      <option value="interior">内角 (0°〜180°)</option>
                      <option value="flexion">屈曲角 (180° − 内角)</option>
                      <option value="signed">符号付き角度 (-180°〜+180°)</option>
                    </select>
                  </div>
                </>
              ) : (
                <>
                  <div className="field-row">
                    <span className="field-label">対象点</span>
                    <select
                      className="select-box"
                      value={velPoint}
                      onChange={(e) => setVelPoint(e.target.value)}
                    >
                      {allPointOptions.map((o) => (
                        <option key={o.name} value={o.name}>
                          {o.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="field-row">
                    <span className="field-label">出力成分</span>
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 10 }}>
                      {[
                        { key: "vx", label: "水平 Vx" },
                        { key: "vy", label: "鉛直 Vy" },
                        { key: "speed", label: "合成速さ |V|" },
                        { key: "angle_deg", label: "方向角" },
                      ].map((c) => (
                        <label key={c.key} className="checkbox-row">
                          <input
                            type="checkbox"
                            checked={velComps.includes(c.key)}
                            onChange={(e) => {
                              setVelComps((prev) =>
                                e.target.checked
                                  ? [...prev, c.key]
                                  : prev.filter((x) => x !== c.key)
                              );
                            }}
                          />
                          {c.label}
                        </label>
                      ))}
                    </div>
                  </div>

                  <div className="field-row">
                    <span className="field-label">微分アルゴリズム</span>
                    <select
                      className="select-box"
                      value={velDiff}
                      onChange={(e) =>
                        setVelDiff(e.target.value as "central" | "savgol")
                      }
                    >
                      <option value="central">中心差分 (標準)</option>
                      <option value="savgol">Savitzky-Golay 1階微分</option>
                    </select>
                  </div>
                </>
              )}

              <div className="field-row">
                <span className="field-label">表示・出力ラベル</span>
                <input
                  type="text"
                  className="input-text"
                  placeholder={defaultLabel}
                  value={customLabel}
                  onChange={(e) => setCustomLabel(e.target.value)}
                />
              </div>
            </div>
          </div>
        </div>

        <div className="modal-footer">
          <button type="button" className="btn" onClick={onClose}>
            キャンセル
          </button>
          <button type="button" className="btn btn-primary" onClick={handleSubmit}>
            指標を追加
          </button>
        </div>
      </div>
    </div>
  );
};
