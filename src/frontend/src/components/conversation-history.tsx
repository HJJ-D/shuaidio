"use client";

import { useEffect, useRef } from "react";

export type ConversationMessage = {
  id: string;
  role: "user" | "assistant";
  content: string;
  // ISO timestamp 或预格式化的 HH:MM:SS；空时不显示。
  timestamp?: string;
};

export type ConversationHistoryProps = {
  messages: ConversationMessage[];
  // 容器最大高度（px）。超过会内部滚动。
  maxHeight?: number;
};

const DEFAULT_MAX_HEIGHT = 220;

export function ConversationHistory({
  messages,
  maxHeight = DEFAULT_MAX_HEIGHT,
}: ConversationHistoryProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null);

  // 新消息进来时自动滚到底（chat-style 体验）。
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
  }, [messages.length]);

  const count = messages.length;

  return (
    <div className="conversation-log border border-rule bg-[rgba(42,31,21,0.04)]">
      <div className="flex items-center justify-between border-b border-dashed border-rule px-3.5 py-2 font-mono text-[10px] tracking-[2.5px] text-ember-dim">
        <span>▤ TRANSMISSION LOG</span>
        <span className="text-ink-faded">
          {count === 0 ? "EMPTY" : `${count} MSG${count === 1 ? "" : "S"}`}
        </span>
      </div>

      {count === 0 ? (
        <div className="conversation-empty px-4 py-6 text-center font-typewriter text-[13px] tracking-[1px] text-ink-faded">
          no transmissions yet · start talking to DJ
        </div>
      ) : (
        <div
          ref={scrollRef}
          className="flex flex-col gap-2 overflow-y-auto px-3.5 py-3"
          style={{ maxHeight }}
        >
          {messages.map((m) => (
            <MessageRow key={m.id} message={m} />
          ))}
        </div>
      )}
    </div>
  );
}

function MessageRow({ message }: { message: ConversationMessage }) {
  const isUser = message.role === "user";
  const time = formatTime(message.timestamp);
  // ROLE marker 用 ASCII 符号 + 不同颜色 token 区分角色
  const marker = isUser ? "YOU" : "DJ";
  const markerCls = isUser ? "text-ink-faded" : "text-ember-dim";

  return (
    <div className="conversation-row grid grid-cols-[64px_28px_minmax(0,1fr)] items-start gap-2.5 font-typewriter text-[13px] leading-[1.45]">
      <span className="font-mono text-[10px] tracking-[1.5px] text-ink-faded">
        {time}
      </span>
      <span className={`font-mono text-[10px] tracking-[2px] ${markerCls}`}>
        {marker} ▸
      </span>
      <span className={isUser ? "conversation-message text-ink-soft" : "conversation-message text-ink"}>
        {message.content}
      </span>
    </div>
  );
}

function formatTime(ts: string | undefined): string {
  if (!ts) return "--:--:--";
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return ts;
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  const ss = String(d.getSeconds()).padStart(2, "0");
  return `${hh}:${mm}:${ss}`;
}

export const DEMO_CONVERSATION: ConversationMessage[] = [
  {
    id: "m1",
    role: "user",
    content: "想听点雨夜安静的歌",
    timestamp: "2026-05-20T21:15:33",
  },
  {
    id: "m2",
    role: "assistant",
    content:
      "雨夜啊。这种时候，安静最重要。我翻了翻你的歌单，给你挑了 3 首很贴合的。",
    timestamp: "2026-05-20T21:15:48",
  },
  {
    id: "m3",
    role: "user",
    content: "再来一首温度感强一点的",
    timestamp: "2026-05-20T21:17:02",
  },
  {
    id: "m4",
    role: "assistant",
    content:
      "明白。换个方向 — Joe Hisaishi 的 Summer，钢琴像窗外晒过的木头一样温。",
    timestamp: "2026-05-20T21:17:14",
  },
];
