import React from "react";

export type WorkflowStep = 1 | 2 | 3;

interface TopBarProps {
  step: WorkflowStep;
  canProceed: boolean;
  onStepChange: (step: WorkflowStep) => void;
}

const STEPS: { id: WorkflowStep; num: string; label: string }[] = [
  { id: 1, num: "01", label: "入力・正規化" },
  { id: 2, num: "02", label: "平滑化" },
  { id: 3, num: "03", label: "物理量算出" },
];

export const TopBar: React.FC<TopBarProps> = ({
  step,
  canProceed,
  onStepChange,
}) => {
  return (
    <header className="topbar">
      <nav className="stepper" aria-label="解析ステップ">
        {STEPS.map((s, idx) => {
          const isActive = step === s.id;
          const isDone = s.id < step || (s.id === 1 && canProceed && step > 1);
          const disabled = s.id > 1 && !canProceed;
          return (
            <React.Fragment key={s.id}>
              {idx > 0 && <span className="step-sep" aria-hidden="true" />}
              <button
                type="button"
                disabled={disabled}
                className={`step-pill ${isActive ? "active" : ""} ${isDone ? "done" : ""}`}
                onClick={() => onStepChange(s.id)}
              >
                <span className="step-num">{s.num}</span>
                <span>{s.label}</span>
              </button>
            </React.Fragment>
          );
        })}
      </nav>
    </header>
  );
};
