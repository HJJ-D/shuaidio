"use client";

import { useState, useSyncExternalStore, type FormEvent, type ReactNode } from "react";

export type ReasoningStep = {
  key: string;
  value: string;
  tag: "INPUT" | "LLM" | "RAG" | "PLAN" | "TOOL";
};

export type ConsoleProps = {
  // LangGraph thread_id 的末 4-12 位 hex —— 取代之前虚构的递增 transmissionId。
  // 接 SSE done 事件后会从后端拿真实 thread_id。
  threadHandle: string;
  stack: string[];
  speech: string;
  reasoning: ReasoningStep[];
  // 输入框的初始值。仅在挂载时使用，发送后内部清空。
  userPrompt?: string;
  // 输入框的灰色提示。设默认 placeholder 引导用户。
  placeholder?: string;
  status: "idle" | "thinking" | "active";
  // 流式中禁止再次提交，避免触发并发 SSE。
  disabled?: boolean;
  onSubmit?: (prompt: string) => void;
  // 深度推荐（杀手锏）：用输入框内容当 vibe（可空→随机）。强制走 deep_discover。
  onDeepDiscover?: (vibe: string) => void;
  // 内联在 DJ 台词右上角的操作槽（当前放推荐来源开关）。
  actions?: ReactNode;
};

const STATUS_LABEL: Record<ConsoleProps["status"], string> = {
  idle: "IDLE",
  thinking: "THINKING",
  active: "ACTIVE",
};

const MOBILE_QUERY = "(max-width: 600px), (max-width: 950px) and (pointer: coarse)";
const isMobileLayout = () => window.matchMedia(MOBILE_QUERY).matches;
const isServerMobileLayout = () => false;
function subscribeToLayout(callback: () => void) {
  const media = window.matchMedia(MOBILE_QUERY);
  media.addEventListener("change", callback);
  return () => media.removeEventListener("change", callback);
}

export function Console({
  threadHandle,
  stack,
  speech,
  reasoning,
  userPrompt = "",
  placeholder = "Ask the DJ…",
  status,
  disabled = false,
  onSubmit,
  onDeepDiscover,
  actions,
}: ConsoleProps) {
  const mobile = useSyncExternalStore(subscribeToLayout, isMobileLayout, isServerMobileLayout);
  const [traceOpen, setTraceOpen] = useState<boolean | null>(null);
  const expanded = traceOpen ?? !mobile;
  // userPrompt is the initial value; once the user starts typing, the
  // input becomes the source of truth. Submit 后清空，准备下一轮。
  const [inputValue, setInputValue] = useState(userPrompt);

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const trimmed = inputValue.trim();
    if (!trimmed || disabled) return;
    onSubmit?.(trimmed);
    setInputValue("");
  };

  return (
    <section aria-label="DJ console" className="dj-console grid grid-cols-[88px_minmax(0,1fr)] border border-rule bg-[linear-gradient(180deg,rgba(42,31,21,0.06)_0%,rgba(42,31,21,0.02)_100%)]">
      <aside className="dj-identity flex flex-col items-center gap-2.5 border-r border-dashed border-rule px-2.5 py-3.5">
        <div className="robot" aria-hidden />
        <div className="text-center font-mono text-[9px] tracking-[2px] text-ember-dim">
          MOODDJ
        </div>
        <div className="text-center font-mono text-[8px] tracking-[1.5px] text-ink-faded">
          ▸ {STATUS_LABEL[status]}
        </div>
      </aside>

      <div className="dj-body flex min-w-0 flex-col gap-2.5 px-4 py-3.5">
        <div className="flex items-center justify-between font-mono text-[10px] tracking-[2px] text-ember-dim">
          <span>THREAD · #{threadHandle}</span>
          <div className="dj-stack flex gap-3.5 text-ink-faded">
            {stack.map((s) => (
              <span key={s} className="stack-tag">
                {s}
              </span>
            ))}
          </div>
        </div>

        <div className="dj-speech flex items-start justify-between gap-3 py-1">
          <p className="min-w-0 font-typewriter text-[15px] leading-[1.5] text-ink">
            {`"${speech}"`}
          </p>
          {actions ? <div className="shrink-0 pt-0.5">{actions}</div> : null}
        </div>

        <div className="dj-trace flex flex-col gap-1.5 border-t border-dashed border-rule pt-2.5">
          <button
            type="button"
            onClick={() => setTraceOpen(!expanded)}
            aria-expanded={expanded}
            className="flex cursor-pointer items-center gap-1.5 self-start border-0 bg-transparent p-0 font-mono text-[9px] tracking-[2.5px] text-ember-dim"
          >
            <span className="text-[8px]">{expanded ? "▼" : "▶"}</span>
            <span>REASONING TRACE · {reasoning.length} STEPS</span>
          </button>

          {expanded && (
            <div className="flex flex-col gap-[3px] border-l-2 border-solid border-ember-dim pl-3.5 font-pixel text-[14px] tracking-[0.5px] text-ink-soft">
              {reasoning.map((r) => (
                <div
                  key={r.key}
                  className="dj-trace-row grid grid-cols-[110px_minmax(0,1fr)_auto] gap-2.5"
                >
                  <span className="text-ink-faded">{r.key}</span>
                  <span className="text-ink">{r.value}</span>
                  <span className="self-center font-mono text-[11px] tracking-[1.5px] text-ember">
                    {r.tag}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>

        <form
          onSubmit={handleSubmit}
          className="dj-form grid grid-cols-[auto_minmax(0,1fr)_auto_auto] items-center gap-3 border border-rule bg-[rgba(42,31,21,0.08)] px-3.5 py-2.5"
        >
          <span className="font-pixel text-[18px] leading-none text-ember">▸</span>
          <input
            type="text"
            value={inputValue}
            onChange={(e) => setInputValue(e.target.value)}
            placeholder={placeholder}
            disabled={disabled}
            aria-label="Prompt"
            autoComplete="off"
            spellCheck={false}
            className="w-full border-0 bg-transparent p-0 font-mono text-[13px] tracking-[0.5px] text-ink-faded outline-none placeholder:text-ink-faded/40 disabled:opacity-50"
          />
          {/* 深度推荐（杀手锏）：用输入框内容当 vibe（可空→随机），强制走 CF 召回。耗时较长。 */}
          {onDeepDiscover && (
            <button
              type="button"
              disabled={disabled}
              title="深度推荐：协同过滤召回曲库外新歌（耗时较长，命中率更高）。输入框留空=随机方向"
              aria-label="深度推荐"
              onClick={() => {
                if (disabled) return;
                onDeepDiscover(inputValue.trim());
                setInputValue("");
              }}
              className="flex h-[30px] items-center gap-1 border border-ember/60 px-2 font-mono text-[9px] tracking-[1.5px] text-ember transition-colors hover:bg-ember hover:text-paper disabled:opacity-40 disabled:cursor-not-allowed"
            >
              ⊙ DEEP
            </button>
          )}
          <button
            type="submit"
            disabled={disabled || !inputValue.trim()}
            aria-label="Send prompt"
            className="send-btn flex h-[30px] w-[38px] items-center justify-center text-[14px] disabled:opacity-40 disabled:cursor-not-allowed"
          >
            ▶
          </button>
        </form>
      </div>
    </section>
  );
}
