import React from "react";
import type { ApproachStepRow } from "../types/api";

interface ApproachStepChartProps {
  rows: ApproachStepRow[];
  onJumpToFrame: (frame: number) => void;
}

export const ApproachStepChart: React.FC<ApproachStepChartProps> = ({
  rows,
  onJumpToFrame,
}) => {
  if (rows.length === 0) return null;

  const W = 740;
  const H = 195;
  const padL = 52;
  const padR = 18;
  const padT = 20;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const vals: number[] = [];
  for (const r of rows) {
    if (r.vx_mean_mps !== null) vals.push(r.vx_mean_mps);
    if (r.vx_max_mps !== null) vals.push(r.vx_max_mps);
    if (r.vx_at_contact_mps !== null) vals.push(r.vx_at_contact_mps);
  }
  const mnRaw = vals.length > 0 ? Math.min(...vals) : 0;
  const mxRaw = vals.length > 0 ? Math.max(...vals) : 10;
  const yMin = Math.max(0, Math.floor(mnRaw - 0.8));
  const yMax = Math.ceil(mxRaw + 0.6);

  const count = rows.length;
  const bandW = plotW / Math.max(1, count);
  const toX = (idx: number) => padL + (idx + 0.5) * bandW;
  const toY = (v: number) =>
    padT + plotH - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((r) => yMin + r * (yMax - yMin));
  const barW = Math.min(34, bandW * 0.48);

  const maxPts = rows
    .map((r, i) =>
      r.vx_max_mps !== null
        ? `${toX(i).toFixed(1)},${toY(r.vx_max_mps).toFixed(1)}`
        : null
    )
    .filter(Boolean)
    .join(" ");

  const conPts = rows
    .map((r, i) =>
      r.vx_at_contact_mps !== null
        ? `${toX(i).toFixed(1)},${toY(r.vx_at_contact_mps).toFixed(1)}`
        : null
    )
    .filter(Boolean)
    .join(" ");

  return (
    <div className="notion-card" style={{ padding: "12px 14px" }}>
      <div className="notion-card-header">
        <div>
          <h3 className="notion-card-title">助走 1歩ごとの水平速度 (Vx)</h3>
          <div className="field-label">
            棒=区間平均速度 / 青線=区間最大速度 / 赤破線=接地瞬間速度（クリックで該当フレームへ移動）
          </div>
        </div>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: "block" }}>
        {yTicks.map((yv, i) => (
          <g key={i}>
            <line
              x1={padL}
              y1={toY(yv)}
              x2={W - padR}
              y2={toY(yv)}
              stroke="#EFEFED"
            />
            <text
              x={padL - 6}
              y={toY(yv) + 3.5}
              textAnchor="end"
              fontSize={10.5}
              fill="#787774"
              className="num"
            >
              {yv.toFixed(1)}
            </text>
          </g>
        ))}

        <line
          x1={padL}
          y1={padT}
          x2={padL}
          y2={padT + plotH}
          stroke="#C7C6C0"
        />
        <line
          x1={padL}
          y1={padT + plotH}
          x2={W - padR}
          y2={padT + plotH}
          stroke="#C7C6C0"
        />

        {rows.map((r, i) => {
          const cx = toX(i);
          const v = r.vx_mean_mps;
          const barTop = v !== null ? toY(v) : padT + plotH;
          const barH = Math.max(0, padT + plotH - barTop);
          return (
            <g
              key={r.step_index}
              style={{ cursor: "pointer" }}
              onClick={() => onJumpToFrame(r.end_frame)}
            >
              <rect
                x={cx - barW / 2}
                y={barTop}
                width={barW}
                height={barH}
                rx={3}
                fill="#2383E2"
                fillOpacity={0.22}
              />
              <text
                x={cx}
                y={H - 12}
                textAnchor="middle"
                fontSize={10.5}
                fill="#37352F"
                className="num"
              >
                {r.step_index}歩({r.foot})
              </text>
            </g>
          );
        })}

        {maxPts && (
          <polyline
            fill="none"
            stroke="#2383E2"
            strokeWidth={2}
            points={maxPts}
          />
        )}
        {conPts && (
          <polyline
            fill="none"
            stroke="#D44C47"
            strokeWidth={1.6}
            strokeDasharray="4 3"
            points={conPts}
          />
        )}

        {rows.map((r, i) => (
          <g key={`dots-${r.step_index}`}>
            {r.vx_max_mps !== null && (
              <circle
                cx={toX(i)}
                cy={toY(r.vx_max_mps)}
                r={3.5}
                fill="#2383E2"
                style={{ cursor: "pointer" }}
                onClick={() => onJumpToFrame(r.end_frame)}
              >
                <title>{`${r.step_index}歩目 最大: ${r.vx_max_mps.toFixed(2)} m/s`}</title>
              </circle>
            )}
            {r.vx_at_contact_mps !== null && (
              <rect
                x={toX(i) - 3}
                y={toY(r.vx_at_contact_mps) - 3}
                width={6}
                height={6}
                fill="#D44C47"
                style={{ cursor: "pointer" }}
                onClick={() => onJumpToFrame(r.end_frame)}
              >
                <title>{`${r.step_index}歩目 接地時: ${r.vx_at_contact_mps.toFixed(2)} m/s`}</title>
              </rect>
            )}
          </g>
        ))}
      </svg>

      <table className="data-table">
        <thead>
          <tr>
            <th>歩数</th>
            <th>足</th>
            <th className="num">区間F</th>
            <th className="num">歩幅 [m]</th>
            <th className="num">平均Vx [m/s]</th>
            <th className="num">最大Vx [m/s]</th>
            <th className="num">接地Vx [m/s]</th>
            <th className="num">ΔVx</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr
              key={r.step_index}
              className="clickable-row"
              onClick={() => onJumpToFrame(r.end_frame)}
            >
              <td className="num" style={{ fontWeight: 600 }}>
                {r.step_index}
              </td>
              <td>{r.foot}</td>
              <td className="num">
                {r.start_frame}–{r.end_frame}
              </td>
              <td className="num">
                {r.step_length_m !== null ? r.step_length_m.toFixed(2) : "-"}
              </td>
              <td className="num">
                {r.vx_mean_mps !== null ? r.vx_mean_mps.toFixed(2) : "-"}
              </td>
              <td className="num">
                {r.vx_max_mps !== null ? r.vx_max_mps.toFixed(2) : "-"}
              </td>
              <td className="num">
                {r.vx_at_contact_mps !== null
                  ? r.vx_at_contact_mps.toFixed(2)
                  : "-"}
              </td>
              <td className="num">
                {r.delta_vx_mps !== null
                  ? `${r.delta_vx_mps >= 0 ? "+" : ""}${r.delta_vx_mps.toFixed(2)}`
                  : "-"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};
