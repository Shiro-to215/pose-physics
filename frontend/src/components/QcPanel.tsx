import React from "react";
import type { QualityReport } from "../types/api";

interface QcPanelProps {
  qc: QualityReport | null;
}

export const QcPanel: React.FC<QcPanelProps> = ({ qc }) => {
  if (!qc) {
    return (
      <div className="section-block">
        <h3 className="section-title">品質診断 (QC)</h3>
        <div className="field-label">解析を実行すると品質指標が表示されます。</div>
      </div>
    );
  }

  const badgeClass =
    qc.status === "ok" ? "qc-ok" : qc.status === "warn" ? "qc-warn" : "qc-err";
  const badgeText =
    qc.status === "ok" ? "良好" : qc.status === "warn" ? "要確認" : "エラー";

  return (
    <div className="section-block">
      <div className="section-title">
        <span>品質診断 (QC)</span>
        <span className={`qc-badge ${badgeClass}`}>{badgeText}</span>
      </div>

      {qc.warnings.length > 0 && (
        <div style={{ fontSize: 12, color: "var(--qc-warn)" }}>
          {qc.warnings.map((w, i) => (
            <div key={i}>{w}</div>
          ))}
        </div>
      )}

      <table className="data-table">
        <tbody>
          <tr>
            <td>解像度照合</td>
            <td className="num">
              {qc.pose_image_size[0]}×{qc.pose_image_size[1]}{" "}
              {qc.resolution_match ? "(一致)" : "(不一致)"}
            </td>
          </tr>
          <tr>
            <td>有効フレーム範囲</td>
            <td className="num">
              {qc.active_start_frame}–{Math.max(0, qc.active_end_frame - 1)} ({qc.active_frame_count}F)
            </td>
          </tr>
          <tr>
            <td>補間率</td>
            <td className="num">{qc.interpolation_ratio_pct.toFixed(1)}%</td>
          </tr>
          <tr>
            <td>急ジャンプ / 端除外</td>
            <td className="num">
              {qc.jump_outlier_count} / {qc.edge_excluded_count} 点
            </td>
          </tr>
          <tr>
            <td>進行方向 / 地面補正</td>
            <td className="num">
              {qc.x_flipped ? "+X反転" : "原向き"} / {-qc.ground_y_offset_m >= 0 ? "+" : ""}
              {(-qc.ground_y_offset_m).toFixed(2)} m
            </td>
          </tr>
          {qc.projective_w_min !== null && qc.projective_w_max !== null && (
            <tr>
              <td>射影分母 w 範囲</td>
              <td className="num">
                {qc.projective_w_min.toFixed(3)}–{qc.projective_w_max.toFixed(3)}
              </td>
            </tr>
          )}
        </tbody>
      </table>

      <div className="field-label" style={{ marginTop: 4 }}>
        体節長の一貫性 (ホモグラフィ検証)
      </div>
      <table className="data-table">
        <thead>
          <tr>
            <th>体節</th>
            <th className="num">中央値</th>
            <th className="num">CV</th>
            <th className="num">前/中/後 [m]</th>
          </tr>
        </thead>
        <tbody>
          {qc.segments.map((seg) => (
            <tr key={seg.name}>
              <td>{seg.label_ja}</td>
              <td className="num">
                {seg.median_m !== null ? `${seg.median_m.toFixed(3)} m` : "-"}
              </td>
              <td className="num">
                {seg.cv_pct !== null ? `${seg.cv_pct.toFixed(1)}%` : "-"}
              </td>
              <td className="num">
                {seg.early_m !== null && seg.mid_m !== null && seg.late_m !== null
                  ? `${seg.early_m.toFixed(2)}/${seg.mid_m.toFixed(2)}/${seg.late_m.toFixed(2)}`
                  : "-"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};
