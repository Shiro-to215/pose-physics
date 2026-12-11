import React, { useState } from "react";
import type { PresetItem } from "../types/api";

interface PresetSelectorProps {
  title: string;
  presets: PresetItem[];
  activePreset: string;
  placeholder: string;
  onSelect: (name: string) => void;
  onSave: (name: string) => Promise<void>;
  onDelete: (name: string) => Promise<void>;
}

export const PresetSelector: React.FC<PresetSelectorProps> = ({
  title,
  presets,
  activePreset,
  placeholder,
  onSelect,
  onSave,
  onDelete,
}) => {
  const [savingName, setSavingName] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const selectedItem = presets.find((p) => p.name === activePreset);
  const canDelete = Boolean(selectedItem && selectedItem.builtin !== "true");

  const handleConfirmSave = async () => {
    const trimmed = (savingName ?? "").trim();
    if (!trimmed) return;
    setBusy(true);
    try {
      await onSave(trimmed);
      setSavingName(null);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="section-block">
      <div className="section-title">
        <span>{title}</span>
        {savingName === null && (
          <button
            type="button"
            className="btn btn-sm btn-ghost"
            onClick={() => setSavingName("")}
          >
            + 保存
          </button>
        )}
      </div>

      <div className="preset-strip">
        <div className="input-with-btn">
          <select
            className="select-box"
            value={activePreset}
            onChange={(e) => onSelect(e.target.value)}
          >
            {presets.map((p) => (
              <option key={p.name} value={p.name}>
                {p.label}
              </option>
            ))}
          </select>
          {canDelete && (
            <button
              type="button"
              className="btn btn-sm btn-danger-ghost"
              title="選択中のプリセットを削除"
              disabled={busy}
              onClick={async () => {
                setBusy(true);
                try {
                  await onDelete(activePreset);
                } finally {
                  setBusy(false);
                }
              }}
            >
              削除
            </button>
          )}
        </div>

        {savingName !== null && (
          <div className="input-with-btn">
            <input
              type="text"
              className="input-text"
              placeholder={placeholder}
              value={savingName}
              onChange={(e) => setSavingName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") void handleConfirmSave();
                if (e.key === "Escape") setSavingName(null);
              }}
              autoFocus
            />
            <button
              type="button"
              className="btn btn-primary btn-sm"
              disabled={!savingName.trim() || busy}
              onClick={() => void handleConfirmSave()}
            >
              保存
            </button>
            <button
              type="button"
              className="btn btn-sm btn-ghost"
              onClick={() => setSavingName(null)}
            >
              取消
            </button>
          </div>
        )}
      </div>
    </div>
  );
};
