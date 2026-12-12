import { Fragment } from "react";

export type AgentStep = {
  label: string;
  detail?: string;
  status: "done" | "active" | "pending";
};

type AgentTraceStripProps = {
  steps: AgentStep[];
  elapsed: string;
};

export function AgentTraceStrip({ steps, elapsed }: AgentTraceStripProps) {
  return (
    <div className="agent-trace flex items-center gap-[14px] border border-rule bg-[linear-gradient(180deg,rgba(42,31,21,0.06)_0%,rgba(42,31,21,0.12)_100%)] px-[14px] py-2.5 font-mono text-[11px] tracking-[1.5px]">
      <div className="font-bold text-ember-dim">AGENT</div>

      <div className="agent-steps flex min-w-0 flex-1 items-center gap-2">
        {steps.map((step, i) => (
          <Fragment key={`${step.label}-${i}`}>
            {i > 0 && <div className="trace-sep" aria-hidden />}
            <Step step={step} />
          </Fragment>
        ))}
      </div>

      <div className="font-pixel text-[18px] text-ember">{elapsed}</div>
    </div>
  );
}

function Step({ step }: { step: AgentStep }) {
  const isActive = step.status === "active";
  return (
    <div
      className={
        "flex items-center gap-1.5 whitespace-nowrap " +
        (isActive ? "font-bold text-ember" : "text-ink-faded")
      }
    >
      <span className={`trace-dot ${step.status}`} />
      <span>
        {step.label}
        {step.detail ? ` · ${step.detail}` : ""}
      </span>
    </div>
  );
}
