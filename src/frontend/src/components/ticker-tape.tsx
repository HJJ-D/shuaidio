"use client";

import { Fragment, useState, type ReactNode } from "react";

export type TickerEvent = {
  id: string;
  timestamp: string;
  // type 是装饰用 —— 渲染时只用 message。放宽为 string 兼容 hook 的
  // tool_call/tool_result/intent/info 命名，也兼容旧 demo 的 rank/embed 等。
  type: string;
  message: string;
};

export type TickerTapeProps = {
  events: TickerEvent[];
  isLive: boolean;
  onPause?: () => void;
  onExport?: () => void;
};

export function TickerTape({ events, isLive, onPause, onExport }: TickerTapeProps) {
  // Agent feed 默认折叠 —— 内容随使用堆积，价值低，点 header 才展开。
  const [open, setOpen] = useState(false);
  const expanded: "true" | "false" = open ? "true" : "false";

  return (
    <div className={open ? "ticker open" : "ticker"}>
      <div className="ticker-header">
        <button
          type="button"
          className={isLive ? "ticker-title" : "ticker-title idle"}
          onClick={() => setOpen((v) => !v)}
          aria-expanded={expanded}
        >
          <span className="ticker-caret" aria-hidden>
            {open ? "▾" : "▸"}
          </span>
          AGENT · LIVE
          {!open && events.length > 0 ? (
            <span className="ticker-count">{events.length}</span>
          ) : null}
        </button>
        <div className="ticker-controls">
          <button type="button" onClick={onPause}>▣ PAUSE</button>
          <button type="button" onClick={onExport}>↧ EXPORT</button>
        </div>
      </div>

      {open ? (
        <>
          <div className="tape">
            {events.map((event, i) => {
              const isNow = i === 0;
              return (
                <div key={event.id} className={isNow ? "tape-row now" : "tape-row"}>
                  <div className="tape-time">
                    {formatTime(event.timestamp)}
                    {isNow ? " · NOW" : ""}
                  </div>
                  <div className="tape-msg">{renderMessage(event.message)}</div>
                </div>
              );
            })}
          </div>

          <div className="tape-perf" />
        </>
      ) : null}
    </div>
  );
}

// **bold** → <span class="em">bold</span>; everything else is plain text.
// Deliberately not using a markdown lib — single token, trivial state machine.
function renderMessage(msg: string): ReactNode[] {
  return msg.split(/(\*\*[^*]+\*\*)/g).map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return (
        <span key={i} className="em">
          {part.slice(2, -2)}
        </span>
      );
    }
    return <Fragment key={i}>{part}</Fragment>;
  });
}

// Accepts either a parseable Date (ISO, RFC) or a pre-formatted HH:MM:SS string.
// Unparseable inputs pass through unchanged so callers can hand-format if needed.
function formatTime(ts: string): string {
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return ts;
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  const ss = String(d.getSeconds()).padStart(2, "0");
  return `${hh}:${mm}:${ss}`;
}

export const DEMO_TICKER_EVENTS: TickerEvent[] = [
  {
    id: "e1",
    timestamp: "21:18:04",
    type: "rank",
    message: "**▸ rank** selected **Kong** · cos 0.86 · ΔBPM −1",
  },
  {
    id: "e2",
    timestamp: "21:17:51",
    type: "info",
    message: "candidates filtered: 847 → 124 → **12**",
  },
  {
    id: "e3",
    timestamp: "21:17:47",
    type: "embed",
    message: "**▸ embed** CLAP encode 〈mood=melancholy〉",
  },
  {
    id: "e4",
    timestamp: "21:17:45",
    type: "policy",
    message: "policy loaded · **night_descent_v3**",
  },
  {
    id: "e5",
    timestamp: "21:17:39",
    type: "plan",
    message: "**▸ plan** 6-track arc · ↓valence ↘energy",
  },
];
